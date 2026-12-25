#!/bin/sh
# Build the JuniorHome native app .deb.
# Protocol: goldend-osai-omega/1
# Architecture-neutral: builds for the host architecture reported by dpkg (amd64 tested;
# arm64 has not been built or tested).
# Usage: native/packaging/build-deb.sh [output-dir]
set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
NATIVE=$(dirname -- "$HERE")
JH=$(dirname -- "$NATIVE")
RUNROOT=$(dirname -- "$JH")
REPOS="${JH_REPOS_SRC:-$RUNROOT/repos}"
VERSION=$(sed -n 's/^VERSION = "\(.*\)"/\1/p' "$NATIVE/jhcore/__init__.py")
ARCH=$(dpkg --print-architecture)
OUT=${1:-$NATIVE/packaging/deb}
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
ROOT="$STAGE/juniorhome_${VERSION}_${ARCH}"
LIB="$ROOT/opt/juniorhome/lib"
RES="$ROOT/opt/juniorhome/resources"
mkdir -p "$LIB" "$RES/repos" "$ROOT/opt/juniorhome/bin" "$ROOT/usr/bin" "$ROOT/usr/share/applications" \
  "$ROOT/usr/share/icons/hicolor/scalable/apps" "$ROOT/DEBIAN" "$ROOT/usr/share/doc/juniorhome"

# app code
cp -r "$NATIVE/jhcore" "$NATIVE/jhapp" "$LIB/"
mkdir -p "$LIB/ports"
cp -r "$JH/ports/scene" "$LIB/ports/"
[ -f "$JH/ports/__init__.py" ] && cp "$JH/ports/__init__.py" "$LIB/ports/" || : > "$LIB/ports/__init__.py"
if [ -d "$JH/ports/osai" ]; then cp -r "$JH/ports/osai" "$LIB/ports/"; else echo "warning: ports/osai missing" >&2; fi

# JuniorHome modules used in-process
mkdir -p "$RES/juniorhome"
for d in packs/stonefield packs/fieldcore src/juniorclimbs kernel/kinship kernel/trit_mcp web3node; do
  mkdir -p "$RES/juniorhome/$d"
  cp -r "$JH/$d/." "$RES/juniorhome/$d/"
done
for f in src/__init__.py kernel/__init__.py; do [ -f "$JH/$f" ] && cp "$JH/$f" "$RES/juniorhome/$f" || true; done
cp "$JH/LICENSE" "$RES/juniorhome/LICENSE"
mkdir -p "$RES/frameforge" "$RES/frameforge2d"
cp -r "$REPOS/FrameForge/python" "$REPOS/FrameForge/data" "$RES/frameforge/"
for f in LICENSE LICENSE.md LEGAL.md NOTICE; do [ -f "$REPOS/FrameForge/$f" ] && cp "$REPOS/FrameForge/$f" "$RES/frameforge/"; done
cp -r "$REPOS/FrameForge2D/engine" "$RES/frameforge2d/"
for f in LICENSE LICENSE.md; do [ -f "$REPOS/FrameForge2D/$f" ] && cp "$REPOS/FrameForge2D/$f" "$RES/frameforge2d/"; done
# ports/osai finds sibling repos by name under JH_REPOS (resources/repos), so the scene
# source repos are linked there under their repo names (relative links, no copies).
ln -s ../frameforge "$RES/repos/FrameForge"
ln -s ../frameforge2d "$RES/repos/FrameForge2D"
for r in JuniorOmega JuniorLLM JuniorStock; do
  [ -d "$REPOS/$r" ] && cp -r "$REPOS/$r" "$RES/repos/$r"
done

# nothing web or script-generated ships: drop JS/TS/HTML, caches, VCS data, sourcemaps
find "$ROOT" \( -name '*.js' -o -name '*.mjs' -o -name '*.cjs' -o -name '*.ts' -o -name '*.tsx' -o -name '*.jsx' \
  -o -name '*.html' -o -name '*.htm' -o -name '*.map' -o -name '*.pyc' \) -print -delete > "$STAGE/removed.txt" || true
find "$ROOT" -type d \( -name '__pycache__' -o -name '.git' -o -name '.github' \) -prune -exec rm -rf {} +
find "$ROOT" -type d \( -name node_modules -o -name tests -o -name test \) -prune -exec rm -rf {} +

install -m 755 "$HERE/juniorhome" "$ROOT/opt/juniorhome/bin/juniorhome"
ln -s /opt/juniorhome/bin/juniorhome "$ROOT/usr/bin/juniorhome"
install -m 755 "$HERE/uninstall.sh" "$ROOT/usr/bin/juniorhome-uninstall"
install -m 644 "$HERE/juniorhome.desktop" "$ROOT/usr/share/applications/juniorhome.desktop"
install -m 644 "$HERE/juniorhome.svg" "$ROOT/usr/share/icons/hicolor/scalable/apps/juniorhome.svg"
cp "$HERE/copyright" "$ROOT/usr/share/doc/juniorhome/copyright"
cp "$HERE/changelog" "$ROOT/usr/share/doc/juniorhome/changelog"
gzip -9 -n "$ROOT/usr/share/doc/juniorhome/changelog"
cp "$STAGE/removed.txt" "$ROOT/usr/share/doc/juniorhome/excluded-web-files.txt"

SIZE=$(du -sk "$ROOT/opt" "$ROOT/usr" | awk '{s+=$1} END {print s}')
cat > "$ROOT/DEBIAN/control" <<CTRL
Package: juniorhome
Version: $VERSION
Section: utils
Priority: optional
Architecture: $ARCH
Maintainer: JuniorCloud LLC
Installed-Size: $SIZE
Depends: python3 (>= 3.10), python3-gi, python3-gi-cairo, gir1.2-gtk-4.0, libgtk-4-1
Recommends: python3-grpcio, python3-numpy
Description: JuniorHome native Linux desktop app
 Local JuniorCloud hub with a native GTK4 window: Scene (2D fight module),
 StoneField, avatar, JuniorOmega visuals, KoiRig, JuniorLLM prompts, inference
 status, hardware, JuniorStock paper research, repo catalogue, JuniorClimbs
 records and a module builder. Runs offline, loopback only, no browser runtime.
CTRL
mkdir -p "$OUT"
dpkg-deb --root-owner-group -Zxz --build "$ROOT" "$OUT/juniorhome_${VERSION}_${ARCH}.deb" >/dev/null
echo "$OUT/juniorhome_${VERSION}_${ARCH}.deb"
