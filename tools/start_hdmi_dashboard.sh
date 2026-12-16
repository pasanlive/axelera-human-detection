#!/usr/bin/env bash
# ==============================================================================
# Upside AI Box — Full Interactive HDMI Dashboard Launcher (Kiosk Mode)
#
# Run this on the host RK3588 desktop OS (outside Docker) to display the full
# interactive Web Dashboard fullscreen on the connected HDMI monitor.
#
# Usage:
#   ./tools/start_hdmi_dashboard.sh                         # Launch fullscreen kiosk (http://localhost:8000)
#   ./tools/start_hdmi_dashboard.sh --url http://127.0.0.1:8000
#   ./tools/start_hdmi_dashboard.sh --install-autostart     # Auto-launch on HDMI at boot/login
#   ./tools/start_hdmi_dashboard.sh --remove-autostart      # Remove boot autostart entry
# ==============================================================================
set -u

DASHBOARD_URL="http://127.0.0.1:8000"
DISPLAY_NUM="${DISPLAY:-:0}"
INSTALL_AUTOSTART=0
REMOVE_AUTOSTART=0
ONCE=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --url)
            DASHBOARD_URL="${2:-$DASHBOARD_URL}"
            shift 2
            ;;
        --display)
            DISPLAY_NUM="${2:-$DISPLAY_NUM}"
            shift 2
            ;;
        --install-autostart)
            INSTALL_AUTOSTART=1
            shift
            ;;
        --remove-autostart)
            REMOVE_AUTOSTART=1
            shift
            ;;
        --once)
            ONCE=1
            shift
            ;;
        -h|--help)
            sed -n '2,15p' "$0"
            exit 0
            ;;
        *)
            echo "[HDMI KIOSK] Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
AUTOSTART_DIR="${HOME}/.config/autostart"
AUTOSTART_FILE="${AUTOSTART_DIR}/upside-hdmi-dashboard.desktop"

if [[ "$REMOVE_AUTOSTART" -eq 1 ]]; then
    rm -f "$AUTOSTART_FILE"
    echo "[HDMI KIOSK] Removed autostart entry: $AUTOSTART_FILE"
    exit 0
fi

if [[ "$INSTALL_AUTOSTART" -eq 1 ]]; then
    mkdir -p "$AUTOSTART_DIR"
    cat > "$AUTOSTART_FILE" <<EOF
[Desktop Entry]
Type=Application
Name=Upside AI Box HDMI Dashboard
Comment=Full Interactive Upside AI Box Dashboard on HDMI
Exec=${SCRIPT_PATH} --url ${DASHBOARD_URL}
Terminal=false
X-GNOME-Autostart-enabled=true
EOF
    chmod +x "$SCRIPT_PATH"
    echo "[HDMI KIOSK] Installed desktop autostart: $AUTOSTART_FILE"
    echo "[HDMI KIOSK] The RK3588 will now open the interactive dashboard fullscreen on HDMI at boot."
    exit 0
fi

export DISPLAY="$DISPLAY_NUM"

# Locate XAUTHORITY if running from SSH
if [[ -z "${XAUTHORITY:-}" ]]; then
    for cand in "${HOME}/.Xauthority" "/run/user/$(id -u)/gdm/Xauthority" "/tmp/.Xauth"*; do
        if [[ -f "$cand" ]]; then
            export XAUTHORITY="$cand"
            break
        fi
    done
fi

# Append ?kiosk=1 so the dashboard shows the LAN URL badge and enables kiosk polish
if [[ "$DASHBOARD_URL" == *"?"* ]]; then
    KIOSK_URL="${DASHBOARD_URL}&kiosk=1"
else
    KIOSK_URL="${DASHBOARD_URL%/}/?kiosk=1"
fi

# Find available browser
BROWSER_KIND=""
BROWSER_BIN=""
for b in chromium-browser chromium google-chrome google-chrome-stable; do
    if command -v "$b" >/dev/null 2>&1; then
        BROWSER_KIND="chromium"
        BROWSER_BIN="$(command -v "$b")"
        break
    fi
done
if [[ -z "$BROWSER_BIN" ]] && command -v firefox >/dev/null 2>&1; then
    BROWSER_KIND="firefox"
    BROWSER_BIN="$(command -v firefox)"
fi

if [[ -z "$BROWSER_BIN" ]]; then
    echo "[HDMI KIOSK] ERROR: No Chromium/Chrome/Firefox browser found." >&2
    echo "Install Chromium on the host RK3588 with:" >&2
    echo "  sudo apt-get update && sudo apt-get install -y chromium-browser" >&2
    exit 1
fi

echo "=========================================================="
echo "  Upside AI Box — Interactive HDMI Dashboard (Kiosk)"
echo "  Display: $DISPLAY | Browser: $(basename "$BROWSER_BIN")"
echo "  URL:     $KIOSK_URL"
echo "=========================================================="

# Disable screen blanking / power-save DPMS on HDMI display
if command -v xset >/dev/null 2>&1; then
    xset s off -dpms s noblank 2>/dev/null || true
fi

# Wait until the Web Dashboard server responds
echo "[HDMI KIOSK] Waiting for Upside AI Box web dashboard at ${DASHBOARD_URL}..."
while true; do
    if curl -ksf --max-time 2 "${DASHBOARD_URL}/api/status" >/dev/null 2>&1 \
       || curl -ksf --max-time 2 "${DASHBOARD_URL}/" >/dev/null 2>&1; then
        echo "[HDMI KIOSK] Dashboard server is online!"
        break
    fi
    sleep 2
done

PROFILE_DIR="/tmp/upside-hdmi-kiosk-profile"
STOP_REQUESTED=0
BROWSER_PID=""

cleanup() {
    STOP_REQUESTED=1
    if [[ -n "$BROWSER_PID" ]] && kill -0 "$BROWSER_PID" 2>/dev/null; then
        kill "$BROWSER_PID" 2>/dev/null || true
    fi
    exit 0
}
trap cleanup INT TERM

while [[ "$STOP_REQUESTED" -eq 0 ]]; do
    # Clear Chromium crash flags so "Restore pages?" never appears after a power cut
    if [[ "$BROWSER_KIND" == "chromium" && -f "${PROFILE_DIR}/Default/Preferences" ]]; then
        sed -i 's/"exited_cleanly":false/"exited_cleanly":true/g; s/"exit_type":"Crashed"/"exit_type":"Normal"/g' \
            "${PROFILE_DIR}/Default/Preferences" 2>/dev/null || true
    fi

    echo "[HDMI KIOSK] Launching fullscreen interactive dashboard..."
    if [[ "$BROWSER_KIND" == "chromium" ]]; then
        "$BROWSER_BIN" \
            --kiosk \
            --app="$KIOSK_URL" \
            --user-data-dir="$PROFILE_DIR" \
            --noerrdialogs \
            --disable-infobars \
            --disable-session-crashed-bubble \
            --disable-restore-session-state \
            --no-first-run \
            --autoplay-policy=no-user-gesture-required \
            --ignore-certificate-errors \
            --check-for-update-interval=31536000 \
            >/dev/null 2>&1 &
    else
        "$BROWSER_BIN" --kiosk "$KIOSK_URL" >/dev/null 2>&1 &
    fi
    BROWSER_PID=$!
    wait "$BROWSER_PID" || true
    BROWSER_PID=""

    if [[ "$ONCE" -eq 1 || "$STOP_REQUESTED" -eq 1 ]]; then
        break
    fi
    echo "[HDMI KIOSK] Browser exited; relaunching in 3s (press Ctrl+C to stop)..."
    sleep 3
done
