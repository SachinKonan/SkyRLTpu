"""Region guard: every gs:// path a job touches must be in the region of the host that touches it.

Cross-region GCS reads are billed as egress, and every spot recovery re-downloads the caches on a fresh VM, so one
wrong path in a profile multiplies into terabytes (Sept 2026: ~87 TB, ~$1.7k of us-east5 <- us-central2 model
caches). Config.validate() calls check_config() for every profile, and bootstrap calls enforce_on_host() before any
download, comparing against the host's own region from GCE metadata.

A bucket's location comes from BUCKET_LOCATIONS (read with `gcloud storage buckets list` on 2026-12-17) or the
profile's ``bucket_locations`` field. An unknown bucket is refused: its region cannot be proven. A multi- or
dual-region location counts as cross-region unless it names the host region explicitly.
"""
import json
import os
import re
import urllib.request

# gcloud storage buckets list --format='value(name,location,locationType)', 2026-12-17: all single-region.
BUCKET_LOCATIONS = {
    'sk7524-tinker-tpu-us-east5': 'us-east5',
    'sk7524-tinker-tpu-us-central1': 'us-central1',
    'sk7524-tinker-tpu-us-central2': 'us-central2',
    'sk7524-tinker-tpu-us-east1': 'us-east1',
    'sk7524-tinker-tpu-us-south1': 'us-south1',
    'sk7524-tinker-tpu-asia-northeast1': 'asia-northeast1',
    'sk7524-tinker-tpu-europe-west4': 'europe-west4',
    'sk7524-pallas-arena-us-east5': 'us-east5',
}
# Predefined dual-regions (GCS docs). Multi-regions (US, EU, ASIA) list no regions: always cross-region.
DUAL_REGIONS = {
    'nam4': ('us-central1', 'us-east1'),
    'eur4': ('europe-north1', 'europe-west4'),
    'asia1': ('asia-northeast1', 'asia-northeast2'),
}
URI = re.compile(r"gs://[^\s\"'<>,;]+")


def zone_region(zone):
    """'us-central2-b' -> 'us-central2'; a region passes through unchanged."""
    zone = (zone or '').strip().lower()
    if re.fullmatch(r'[a-z]+-[a-z]+[0-9]+-[a-z]', zone):
        return zone.rsplit('-', 1)[0]
    if re.fullmatch(r'[a-z]+-[a-z]+[0-9]+', zone):
        return zone
    raise ValueError(f'region guard: cannot read a region from zone {zone!r}')


def location_regions(location):
    """Regions a bucket location serves in-region: one region, a dual-region's pair, or () for a multi-region."""
    location = (location or '').strip().lower()
    if location in DUAL_REGIONS:
        return DUAL_REGIONS[location]
    if '+' in location:   # configurable dual-region written as 'us-east5+us-central1'
        return tuple(sorted(r for r in location.split('+') if r))
    if re.fullmatch(r'[a-z]+-[a-z]+[0-9]+', location):
        return (location,)
    return ()


def storage_uris(value):
    """Every gs:// URI anywhere inside a nested dict / list / string."""
    if isinstance(value, dict):
        for item in value.values():
            yield from storage_uris(item)
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            yield from storage_uris(item)
    elif isinstance(value, str):
        yield from URI.findall(value)


def bucket_of(uri):
    return uri[len('gs://'):].split('/', 1)[0]


def violations(uris, region, locations=None):
    """[(uri, reason)] for every URI whose bucket is not provably in `region`."""
    known = dict(BUCKET_LOCATIONS)
    known.update({k.removeprefix('gs://').rstrip('/'): v for k, v in (locations or {}).items()})
    out = []
    for uri in sorted(set(uris)):
        bucket = bucket_of(uri)
        if not bucket or '*' in bucket or '{' in bucket:
            out.append((uri, 'not a concrete bucket'))
            continue
        if bucket not in known:
            out.append((uri, f'bucket {bucket} has no known location (add it to bucket_locations)'))
            continue
        regions = location_regions(known[bucket])
        if region not in regions:
            out.append((uri, f'bucket {bucket} is in {known[bucket]}, host region is {region}'))
    return out


def check(uris, region, locations=None, what='job'):
    bad = violations(uris, region, locations)
    if bad:
        lines = '; '.join(f'{u} ({r})' for u, r in bad[:8])
        raise ValueError(f'region guard: {len(bad)} cross-region or unproven gs:// path(s) for a {region} {what}: '
                         f'{lines}{" ..." if len(bad) > 8 else ""}')
    return region


_METADATA = {}


def metadata_region(timeout=2.0, opener=None):
    """This GCE/TPU VM's region from the metadata server, or None off GCP (cached per process)."""
    if 'region' in _METADATA and opener is None:
        return _METADATA['region']
    request = urllib.request.Request('http://169.254.169.254/computeMetadata/v1/instance/zone',
                                     headers={'Metadata-Flavor': 'Google'})
    try:
        with (opener or urllib.request.urlopen)(request, timeout=timeout) as response:
            zone = response.read().decode().strip().rsplit('/', 1)[-1]
        region = zone_region(zone)
    except Exception:
        region = None
    if opener is None:
        _METADATA['region'] = region
    return region


# The Jane Street window data / checkpoints / calibrations (tpu.science.janestreet.settings.BUCKET, family-hashed so
# it cannot move): a JS grading host outside this region must have them seeded from a region copy (region_seeded).
JANESTREET_BUCKET = 'gs://sk7524-tinker-tpu-us-east5/janestreet'

# bootstrap.ensure_uv's archive (uv 0.13.12, sha256 pinned in bootstrap.py): read from the job's own bucket, never
# a fixed region's. SKYRL_UV_ARCHIVE still overrides, and is region-checked like any other path.
UV_ARCHIVE_NAME = 'tools/uv-0.13.12-x86_64-linux.tgz'


def uv_archive(bucket, env=None):
    env = os.environ if env is None else env
    return env.get('SKYRL_UV_ARCHIVE') or bucket.rstrip('/') + '/' + UV_ARCHIVE_NAME


def janestreet_seed_missing(home=None):
    """Windows this host serves whose staged copy (supervise.stage's .complete identity) is absent: supervise would
    download them from JANESTREET_BUCKET."""
    from tpu.science.janestreet import settings as S
    missing = []
    for name in sorted(set(S.chip_windows())):
        w = S.window(name)
        identity = json.dumps({k: w[k] for k in sorted(w) if k != 'calibration'}, sort_keys=True)
        marker = S.staged(name) / '.complete'
        if not (marker.is_file() and marker.read_text() == identity):
            missing.append(name)
    return missing


def enforce_on_host(config, opener=None):
    """Bootstrap's first step, before any download: the profile zone must be this VM's region (GCE metadata; off GCP
    the zone is trusted), every gs:// path of the job must be in it, and seeded datasets must be on disk."""
    region = zone_region(config.effective_zone)
    host = metadata_region(opener=opener)
    if host is not None and host != region:
        raise SystemExit(f'region guard: profile zone {config.effective_zone} is in {region} but this VM is in '
                         f'{host}: refusing to start')
    region = host or region
    try:
        check(config.region_uris(), region, config.bucket_locations, what='host')
    except ValueError as exc:
        raise SystemExit(str(exc) + ': refusing to start') from None
    if 'janestreet' in config.region_seeded and region != location_regions(
            BUCKET_LOCATIONS[bucket_of(JANESTREET_BUCKET)])[0]:
        missing = janestreet_seed_missing()
        if missing:
            raise SystemExit(f'region guard: Jane Street windows {missing} are not seeded on this {region} host '
                             f'(they would download from {JANESTREET_BUCKET}): refusing to start')
    return region
