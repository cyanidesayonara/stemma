#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST_DIR="${ROOT_DIR}/dist/stemma"
APP_DIR="${ROOT_DIR}/build/AppDir"
OUT_APPIMAGE="${ROOT_DIR}/dist/stemma-x86_64.AppImage"
APPIMAGETOOL="${ROOT_DIR}/build/appimagetool"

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

cp "${ROOT_DIR}/packaging/linux/stemma.desktop" "${APP_DIR}/stemma.desktop"
cp "${ROOT_DIR}/packaging/linux/stemma.desktop" "${APP_DIR}/usr/share/applications/stemma.desktop"
cp "${ROOT_DIR}/assets/icons/icon_256.png" "${APP_DIR}/stemma.png"
cp "${ROOT_DIR}/assets/icons/icon_256.png" "${APP_DIR}/usr/share/icons/hicolor/256x256/apps/stemma.png"

cat > "${APP_DIR}/AppRun" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
HERE="$(dirname "$(readlink -f "$0")")"
export LD_LIBRARY_PATH="${HERE}/usr/bin:${LD_LIBRARY_PATH:-}"
exec "${HERE}/usr/bin/stemma" "$@"
EOF
chmod +x "${APP_DIR}/AppRun"

if [ ! -x "${APPIMAGETOOL}" ]; then
    mkdir -p "$(dirname "${APPIMAGETOOL}")"
    curl -fsSL -o "${APPIMAGETOOL}" \
        "https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage"
    chmod +x "${APPIMAGETOOL}"
fi

ARCH=x86_64 "${APPIMAGETOOL}" --appimage-extract-and-run "${APP_DIR}" "${OUT_APPIMAGE}"
echo "Built ${OUT_APPIMAGE}"
