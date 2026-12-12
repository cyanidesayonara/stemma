#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST_DIR="${ROOT_DIR}/dist/stemma"
APP_DIR="${ROOT_DIR}/build/AppDir"
OUT_APPIMAGE="${ROOT_DIR}/dist/stemma-x86_64.AppImage"
APPIMAGETOOL="${ROOT_DIR}/build/appimagetool"
RUNTIME_FILE="${ROOT_DIR}/build/runtime-x86_64"

# Tagged releases with their SHA-256, never the moving "continuous" channel.
# appimagetool downloads the type2 runtime from "continuous" unless it is
# given one, so the runtime is pinned and passed in too.
APPIMAGETOOL_VERSION="1.9.1"
APPIMAGETOOL_URL="https://github.com/AppImage/appimagetool/releases/download/${APPIMAGETOOL_VERSION}/appimagetool-x86_64.AppImage"
APPIMAGETOOL_SHA256="ed4ce84f0d9caff66f50bcca6ff6f35aae54ce8135408b3fa33abfc3cb384eb0"
RUNTIME_VERSION="20251108"
RUNTIME_URL="https://github.com/AppImage/type2-runtime/releases/download/${RUNTIME_VERSION}/runtime-x86_64"
RUNTIME_SHA256="2fca8b443c92510f1483a883f60061ad09b46b978b2631c807cd873a47ec260d"

# fetch_verified PATH URL SHA256: download PATH unless it already matches.
fetch_verified() {
    local path="$1" url="$2" sha256="$3"
    if [ -f "${path}" ] && echo "${sha256}  ${path}" | sha256sum --check --status; then
        return 0
    fi
    mkdir -p "$(dirname "${path}")"
    curl -fsSL -o "${path}.part" "${url}"
    if ! echo "${sha256}  ${path}.part" | sha256sum --check --status; then
        echo "Checksum mismatch for ${url}" >&2
        rm -f "${path}.part"
        exit 1
    fi
    mv "${path}.part" "${path}"
}

if [ ! -x "${DIST_DIR}/stemma" ]; then
    echo "Expected PyInstaller output at ${DIST_DIR}/stemma" >&2
    exit 1
fi

rm -rf "${APP_DIR}"
mkdir -p "${APP_DIR}/usr/bin" \
         "${APP_DIR}/usr/share/applications" \
         "${APP_DIR}/usr/share/icons/hicolor/256x256/apps"

cp -a "${DIST_DIR}/." "${APP_DIR}/usr/bin/"

# Bundle libportaudio.so.2 so sounddevice works even on hosts without it.
PORTAUDIO_LIB="$(ldconfig -p | awk '/libportaudio\.so\.2/ {print $NF; exit}' || true)"
if [ -n "${PORTAUDIO_LIB}" ] && [ -f "${PORTAUDIO_LIB}" ]; then
    cp -L "${PORTAUDIO_LIB}" "${APP_DIR}/usr/bin/libportaudio.so.2"
fi

APP_ID="io.github.cyanidesayonara.stemma"
mkdir -p "${APP_DIR}/usr/share/metainfo"
cp "${ROOT_DIR}/packaging/linux/${APP_ID}.desktop" "${APP_DIR}/${APP_ID}.desktop"
cp "${ROOT_DIR}/packaging/linux/${APP_ID}.desktop" "${APP_DIR}/usr/share/applications/${APP_ID}.desktop"
cp "${ROOT_DIR}/packaging/linux/${APP_ID}.metainfo.xml" "${APP_DIR}/usr/share/metainfo/${APP_ID}.appdata.xml"
cp "${ROOT_DIR}/assets/icons/icon_256.png" "${APP_DIR}/${APP_ID}.png"
cp "${ROOT_DIR}/assets/icons/icon_256.png" "${APP_DIR}/usr/share/icons/hicolor/256x256/apps/${APP_ID}.png"

cat > "${APP_DIR}/AppRun" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
HERE="$(dirname "$(readlink -f "$0")")"
export LD_LIBRARY_PATH="${HERE}/usr/bin:${LD_LIBRARY_PATH:-}"
exec "${HERE}/usr/bin/stemma" "$@"
EOF
chmod +x "${APP_DIR}/AppRun"

fetch_verified "${APPIMAGETOOL}" "${APPIMAGETOOL_URL}" "${APPIMAGETOOL_SHA256}"
chmod +x "${APPIMAGETOOL}"
fetch_verified "${RUNTIME_FILE}" "${RUNTIME_URL}" "${RUNTIME_SHA256}"

ARCH=x86_64 "${APPIMAGETOOL}" --appimage-extract-and-run \
    --runtime-file "${RUNTIME_FILE}" "${APP_DIR}" "${OUT_APPIMAGE}"
echo "Built ${OUT_APPIMAGE}"
