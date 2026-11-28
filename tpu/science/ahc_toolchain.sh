#!/usr/bin/env bash
# Build the pinned AHC (ALE-Bench cpp20-202301) toolchain without Docker.
#
# Parity target: ALE-Bench's yimjk/ale-bench:cpp20-202301 image (dockerfiles/Dockerfile_cpp20_202301_base):
#   GCC 12.2.0 built from source (upstream defaults, --disable-multilib; no default PIE),
#   AtCoder Library v1.5.1, Boost 1.82.0 headers, Eigen 3.4.0 headers (Debian bookworm's libeigen3-dev),
#   GMP 6.2.1 (Debian bookworm's libgmp-dev), and the problem's Rust gen/tester binaries.
# Deviations that do not change generated code: --disable-bootstrap (faster build),
# --disable-nls, GMP linked statically, libstdc++/libgcc linked statically (see ahc_resources.py).
#
# Usage: ahc_toolchain.sh <stage> <download-dir> <build-dir> <tools-src-dir>... (one per problem)
#   stage        install prefix; becomes .science/ahc-toolchain in the CPU runtime tarball
#   download-dir verified source archives (gcc-12.2.0.tar.xz + .sig, boost, eigen, acl, gmp)
#   build-dir    scratch build tree on local disk (deleted at the end)
# Run at low priority: nice -n 19 bash ahc_toolchain.sh ...
set -euo pipefail
STAGE=$(realpath -m "$1"); DL=$(realpath "$2"); BUILD=$(realpath -m "$3"); shift 3
JOBS=${AHC_TOOLCHAIN_JOBS:-8}
GCC=gcc-12.2.0
mkdir -p "$STAGE" "$BUILD"

step() { echo "[$(date -u +%H:%M:%S)] $*"; }

fetch() {  # fetch <url> <file> <sha256>
  local url=$1 file=$2 sum=$3
  if [ ! -f "$DL/$file" ]; then curl -fsSL -o "$DL/$file.part" "$url"; mv "$DL/$file.part" "$DL/$file"; fi
  echo "$sum  $DL/$file" | sha256sum -c --quiet -
}

# ---- sources (sha256 pinned after the first GPG/HTTPS-verified download) ----
echo 'e549cf9cf3594a00e27b6589d4322d70e0720cdd213f39beb4181e06926230ff  '"$DL/$GCC.tar.xz" | sha256sum -c --quiet -
fetch https://archives.boost.io/release/1.82.0/source/boost_1_82_0.tar.gz boost_1_82_0.tar.gz \
  66a469b6e608a51f8347236f4912e27dc5c60c60d7d53ae9bfe4683316c6f04c
fetch https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz eigen-3.4.0.tar.gz \
  8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72
fetch https://github.com/atcoder/ac-library/releases/download/v1.5.1/ac-library.zip ac-library-1.5.1.zip \
  6dc0becebba69bb523ce907a31966fe30d39098935ec6b4b5289c94e42634be1
fetch https://gmplib.org/download/gmp/gmp-6.2.1.tar.xz gmp-6.2.1.tar.xz \
  fd4829912cddd12f84181c3451cc752be224643e87fac497b69edddadc49b4f2

# ---- GCC 12.2.0 ----
if [ ! -x "$STAGE/gcc/bin/g++" ]; then
  step "gcc: unpack"
  rm -rf "$BUILD/src" "$BUILD/obj"; mkdir -p "$BUILD/src" "$BUILD/obj"
  tar -xf "$DL/$GCC.tar.xz" -C "$BUILD/src" --strip-components=1
  (cd "$BUILD/src" && ./contrib/download_prerequisites)  # gmp/mpfr/mpc/isl, sha512-checked by the script
  step "gcc: configure"
  (cd "$BUILD/obj" && "$BUILD/src/configure" --prefix="$STAGE/gcc" --build=x86_64-linux-gnu \
     --disable-multilib --enable-languages=c,c++ --disable-bootstrap --disable-nls)
  step "gcc: make -j$JOBS"
  make -C "$BUILD/obj" -j"$JOBS" > "$BUILD/make.log" 2>&1 || { tail -50 "$BUILD/make.log"; exit 1; }
  make -C "$BUILD/obj" install-strip > "$BUILD/install.log" 2>&1
  rm -rf "$BUILD/src" "$BUILD/obj"
fi
TRIPLE=$(ls "$STAGE/gcc/lib/gcc")
# Only the C/C++ drivers and their back ends are needed at grade time (no LTO back end, no plugin headers, no docs).
rm -rf "$STAGE/gcc/share/man" "$STAGE/gcc/share/info" "$STAGE/gcc/share/gcc-12.2.0/python" \
       "$STAGE/gcc/libexec/gcc/$TRIPLE/12.2.0/plugin" "$STAGE/gcc/lib/gcc/$TRIPLE/12.2.0/plugin" \
       "$STAGE/gcc/libexec/gcc/$TRIPLE/12.2.0/lto1"
[ -x "$STAGE/gcc/bin/g++-12" ] || ln -sf g++ "$STAGE/gcc/bin/g++-12"

# ---- GMP 6.2.1, static only, built by the pinned GCC ----
if [ ! -f "$STAGE/gmp/lib/libgmp.a" ]; then
  step "gmp"
  rm -rf "$BUILD/gmp"; mkdir -p "$BUILD/gmp"; tar -xf "$DL/gmp-6.2.1.tar.xz" -C "$BUILD/gmp" --strip-components=1
  # Generic x86-64 code so the archive runs on every grading CPU (-march=native applies to candidates only).
  (cd "$BUILD/gmp" && CC="$STAGE/gcc/bin/gcc" CXX="$STAGE/gcc/bin/g++" ./configure --prefix="$STAGE/gmp" \
     --host=x86_64-pc-linux-gnu --enable-cxx --disable-shared --enable-static > ../gmp-configure.log 2>&1 \
   && make -j"$JOBS" > ../gmp-make.log 2>&1 && make install > ../gmp-install.log 2>&1)
  rm -rf "$BUILD/gmp" "$STAGE/gmp/share"
fi

# ---- headers: ACL, Boost, Eigen ----
if [ ! -d "$STAGE/ac-library/atcoder" ]; then
  step "acl"; rm -rf "$STAGE/ac-library"; mkdir -p "$STAGE/ac-library"
  (cd "$STAGE/ac-library" && unzip -q "$DL/ac-library-1.5.1.zip" && find . -mindepth 1 -maxdepth 1 ! -name atcoder -exec rm -rf {} +)
fi
if [ ! -d "$STAGE/boost/include/boost" ]; then
  step "boost headers"; rm -rf "$STAGE/boost" "$BUILD/boost"; mkdir -p "$STAGE/boost/include" "$BUILD/boost"
  tar -xzf "$DL/boost_1_82_0.tar.gz" -C "$BUILD/boost" --strip-components=1 boost_1_82_0/boost
  mv "$BUILD/boost/boost" "$STAGE/boost/include/boost"; rm -rf "$BUILD/boost"
fi
if [ ! -d "$STAGE/eigen3/Eigen" ]; then
  step "eigen headers"; rm -rf "$STAGE/eigen3" "$BUILD/eigen"; mkdir -p "$STAGE/eigen3" "$BUILD/eigen"
  tar -xzf "$DL/eigen-3.4.0.tar.gz" -C "$BUILD/eigen" --strip-components=1
  mv "$BUILD/eigen/Eigen" "$BUILD/eigen/unsupported" "$STAGE/eigen3/"; rm -rf "$BUILD/eigen"
fi

# ---- problem tools: gen + tester (Rust, offline after the first vendor) ----
for TOOLS in "$@"; do
  NAME=$(basename "$(dirname "$(realpath "$TOOLS")")")  # .../<problem>/tools
  if [ ! -x "$STAGE/problems/$NAME/tester" ]; then
    step "tools: $NAME"
    rm -rf "$BUILD/tools-$NAME"; cp -r "$TOOLS" "$BUILD/tools-$NAME"
    (cd "$BUILD/tools-$NAME" && cargo build --release --locked --bin gen --bin tester > ../tools-$NAME.log 2>&1)
    mkdir -p "$STAGE/problems/$NAME"
    install -m 0755 "$BUILD/tools-$NAME/target/release/gen" "$BUILD/tools-$NAME/target/release/tester" "$STAGE/problems/$NAME/"
    strip "$STAGE/problems/$NAME/gen" "$STAGE/problems/$NAME/tester"
    rm -rf "$BUILD/tools-$NAME"
  fi
done

# ---- trusted in-sandbox timer (ahc_run.c, next to this script) ----
mkdir -p "$STAGE/bin"
"$STAGE/gcc/bin/gcc" -O2 -Wall -static-libgcc -o "$STAGE/bin/ahc_run" "$(dirname "$(realpath "$0")")/ahc_run.c"
strip "$STAGE/bin/ahc_run"

# ---- smoke test and manifest ----
step "smoke test"
cat > "$BUILD/smoke.cpp" <<'EOF'
#include <bits/stdc++.h>
#include <atcoder/all>
#include <boost/multiprecision/cpp_int.hpp>
#include <Eigen/Dense>
#include <gmpxx.h>
int main() { atcoder::dsu d(3); d.merge(0, 1); mpz_class a = 7; Eigen::Matrix2d m = Eigen::Matrix2d::Identity();
  boost::multiprecision::cpp_int b = 1; b <<= 100; std::cout << d.same(0, 1) << ' ' << a * 6 << ' ' << m(1, 1) << ' ' << (b > 0) << '\n'; }
EOF
"$STAGE/gcc/bin/g++-12" -std=gnu++20 -O2 -DONLINE_JUDGE -DATCODER -march=native -I"$STAGE/ac-library" \
  -I"$STAGE/boost/include" -I"$STAGE/eigen3" -I"$STAGE/gmp/include" -L"$STAGE/gmp/lib" -static-libstdc++ -static-libgcc \
  -o "$BUILD/smoke" "$BUILD/smoke.cpp" -lgmpxx -lgmp
[ "$("$BUILD/smoke")" = "1 42 1 1" ]
"$STAGE/gcc/bin/g++-12" --version | head -1 > "$STAGE/VERSION"
echo "ac-library 1.5.1; boost 1.82.0 headers; eigen 3.4.0; gmp 6.2.1 static" >> "$STAGE/VERSION"
(cd "$STAGE" && find . -type f ! -name MANIFEST.sha256 ! -path './problems/*/suites/*' -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256)
step "done: $(du -sh "$STAGE" | cut -f1), $(wc -l < "$STAGE/MANIFEST.sha256") files"
