#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

[[ $# == 3 ]] || { echo "Usage: $0 VERSION UBUNTU_VERSION OUTPUT_DIR" >&2; exit 2; }
version=$1
ubuntu=$2
output=$3
[[ $ubuntu == 26.04 ]]
case "$version" in
    0~vdm-baseline | 0~vdm-next) ;;
    *)
        [[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]
        ;;
esac

export SOURCE_DATE_EPOCH
SOURCE_DATE_EPOCH=$(git log -1 --format=%ct)
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
chmod 0755 "$stage"
install -d "$stage/DEBIAN" "$stage/usr/bin" "$stage/usr/share/doc/octoscribe"
install -m 0644 LICENSE "$stage/usr/share/doc/octoscribe/copyright"
install -d "$stage/usr/lib/octoscribe"
install -m 0644 octoscribe.py "$stage/usr/lib/octoscribe/"
git ls-files -z src | tar --null -T - -cf - | tar -xf - -C "$stage/usr/lib/octoscribe"
install -m 0644 conf/octoscribe.ini.example "$stage/usr/share/doc/octoscribe/"
cat >"$stage/usr/bin/octoscribe" <<'EOF'
#!/bin/sh
exec /usr/bin/python3 /usr/lib/octoscribe/octoscribe.py "$@"
EOF
chmod 0755 "$stage/usr/bin/octoscribe"

cat >"$stage/DEBIAN/control" <<EOF
Package: octoscribe
Version: $version
Architecture: amd64
Maintainer: OctoLeo <5607939+Llewellynvdm@users.noreply.github.com>
Section: utils
Priority: optional
Depends: python3 (>= 3.11), ffmpeg, git, ca-certificates, python3-openai (>= 2), python3-telethon (>= 1.36), python3-dotenv (>= 1.0.1), python3-tqdm, python3-mutagen
Homepage: https://github.com/octoleo/octoscribe
Description: Acquire audio and manage transcription workspaces
EOF

mkdir -p -- "$output"
name="octoscribe_${version}_ubuntu${ubuntu}_amd64.deb"
dpkg-deb --root-owner-group -Zgzip --build "$stage" "$output/$name"
(cd -- "$output" && sha256sum -- "$name" >"SHA256SUMS-ubuntu$ubuntu")
