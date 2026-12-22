"""TPU-friendly drop-in for craftax_classic.renderer.render_craftax_pixels (craftax 1.4.5).

The original builds the 49x63 map image with 17 full-image masked adds (one per block type) and then
composites every mob with a sequential scan of dynamic_slice / dynamic_update_slice. Under vmap on TPU that
is gather/scatter work on the vector units. Here the map is assembled per 7x7 tile:
  tiles = one_hot(block_id)[63, 17] @ block_tiles[17, 147]            (exact: HIGHEST precision, 0/1 weights)
then the player and each mob class are alpha-composited onto tiles with per-tile occupancy masks computed by
comparison (no scatter), in the same order and with the same arithmetic as the original, so images match
bit for bit (checked by test_fast_render.py). Night, sleep and the inventory strip reuse the original code.

Known difference: if two mobs of the same class (or two arrows) sit on the same tile, the original composites
that texture twice; this composites it once. Craftax mobs do not share tiles, and the exactness test checks it.

Use: import fast_render; fast_render.patch()   # before building the env
"""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from craftax.craftax_classic import renderer as _orig
from craftax.craftax_classic.constants import OBS_DIM, TEXTURES, BlockType, INVENTORY_OBS_HEIGHT

H, W = OBS_DIM  # 7 rows, 9 cols of tiles


def _tiles_of(full, bps):
    """[.., 49, 63, 3] tiled full-map texture -> [.., 7, 7, 3] one tile (they are exact repeats)."""
    return full[..., :bps, :bps, :]


@partial(jax.jit, static_argnums=(1,))
def render_craftax_pixels_fast(state, block_pixel_size):
    bps = block_pixel_size
    tex = TEXTURES[bps]
    P = bps * bps * 3
    obs_dim_array = jnp.array([H, W], dtype=jnp.int32)

    # ---- block tiles via one-hot matmul
    padded_grid = jnp.pad(state.map, (max(OBS_DIM) + 2, max(OBS_DIM) + 2),
                          constant_values=BlockType.OUT_OF_BOUNDS.value)
    tl_corner = state.player_position - obs_dim_array // 2 + max(OBS_DIM) + 2
    # one-hot row/column select instead of dynamic_slice (which vmaps into a per-env loop on TPU); exact
    G0, G1 = padded_grid.shape
    Rm = ((tl_corner[0] + jnp.arange(H))[:, None] == jnp.arange(G0)[None]).astype(jnp.float32)
    Cm = ((tl_corner[1] + jnp.arange(W))[:, None] == jnp.arange(G1)[None]).astype(jnp.float32)
    map_view = jnp.einsum("ig,gh,jh->ij", Rm, padded_grid.astype(jnp.float32), Cm,
                          precision=jax.lax.Precision.HIGHEST).astype(padded_grid.dtype)  # [7, 9]
    nb = len(BlockType)
    block_tiles = jnp.asarray(_tiles_of(np.asarray(tex["full_map_block_textures"]), bps), jnp.float32).reshape(nb, P)
    oh = (map_view.reshape(-1)[:, None] == jnp.arange(nb)[None, :]).astype(jnp.float32)  # [63, 17]
    tiles = jnp.dot(oh, block_tiles, precision=jax.lax.Precision.HIGHEST).reshape(H, W, bps, bps, 3)

    # ---- player (always the centre tile)
    ci, cj = H // 2, W // 2
    pidx = jax.lax.select(state.is_sleeping, 4, state.player_direction - 1)
    sl = (slice(ci * bps, (ci + 1) * bps), slice(cj * bps, (cj + 1) * bps))
    ptex = jnp.asarray(np.asarray(tex["full_map_player_textures"])[:, sl[0], sl[1]])[pidx]
    palpha = jnp.asarray(np.asarray(tex["full_map_player_textures_alpha"])[:, sl[0], sl[1]])[pidx]
    c = tiles[ci, cj]
    tiles = tiles.at[ci, cj].set(c * (1 - palpha) + ptex * palpha)

    rows = jnp.arange(H)
    cols = jnp.arange(W)

    def occupancy(mobs, extra_mask=None):
        local = mobs.position - state.player_position + obs_dim_array // 2  # [N, 2]
        m = mobs.mask if extra_mask is None else jnp.logical_and(mobs.mask, extra_mask)
        hit_r = (local[:, 0:1] == rows[None, :]) & m[:, None]  # [N, 7]
        hit_c = local[:, 1:2] == cols[None, :]  # [N, 9]
        return jnp.any(hit_r[:, :, None] & hit_c[:, None, :], axis=0)  # [7, 9] bool

    def composite(tiles, occ, t, a):
        on = occ.astype(jnp.float32)[:, :, None, None, None]
        # original: (1 - a*on) * bg + (t*on) * a
        return (1 - a * on) * tiles + (t * on) * a

    for name in ("zombie", "cow", "skeleton"):
        mobs = getattr(state, name + "s")
        tiles = composite(tiles, occupancy(mobs), tex[name + "_texture"], tex[name + "_texture_alpha"])

    # arrows: 4 orientation variants (flip if dir0>0 or dir1>0; transpose if dir1 != 0)
    at, aa = tex["arrow_texture"], tex["arrow_texture_alpha"]
    d = state.arrow_directions
    flip = jnp.logical_or(d[:, 0] > 0, d[:, 1] > 0)
    trans = d[:, 1] != 0
    for f in (False, True):
        for tr in (False, True):
            t_, a_ = (jnp.flip(at, 0), jnp.flip(aa, 0)) if f else (at, aa)
            if tr:
                t_, a_ = jnp.transpose(t_, (1, 0, 2)), jnp.transpose(a_, (1, 0, 2))
            sel = jnp.logical_and(flip == f, trans == tr)
            tiles = composite(tiles, occupancy(state.arrows, sel), t_, a_)

    map_pixels = tiles.transpose(0, 2, 1, 3, 4).reshape(H * bps, W * bps, 3)
    return _finish(state, map_pixels, bps)


def _build_finish():
    """Extract the original renderer's code from '# Apply night' to the end, so it is reused unchanged."""
    import inspect, textwrap
    src = inspect.getsource(_orig.render_craftax_pixels.__wrapped__ if hasattr(_orig.render_craftax_pixels, "__wrapped__")
                            else _orig.render_craftax_pixels)
    body = src[src.index("    # Apply night"):]
    code = "def _finish(state, map_pixels, block_pixel_size):\n    textures = TEXTURES[block_pixel_size]\n" + body
    ns = dict(vars(_orig))
    exec(compile(code, "<fast_render._finish>", "exec"), ns)
    return ns["_finish"]


_finish = _build_finish()


def patch():
    """Point the Classic pixel env at the fast renderer."""
    import craftax.craftax_classic.envs.craftax_pixels_env as pe
    pe.render_craftax_pixels = render_craftax_pixels_fast
