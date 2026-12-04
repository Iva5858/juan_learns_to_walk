#!/usr/bin/env bash
# Make the Raspberry Pi reliable on an iPhone's Personal Hotspot. Run ON THE PI, once (it asks for sudo):
#   1. Wi-Fi power saving off: the radio no longer sleeps between packets (the usual cause of lag spikes and
#      dropped links on a hotspot, which make the walker stand still on its link timeout);
#   2. a fixed address on that hotspot only: 172.20.10.14 (iPhone hotspots always use 172.20.10.0/28 and hand out
#      addresses from .2 upward, so .14 is free unless 12 other devices are connected). The dashboard is then always
#      http://172.20.10.14:8000 and ssh <user>@172.20.10.14, with no name lookup (.local names often fail on hotspots);
#   3. that hotspot first, and retried forever: the Pi rejoins by itself when the phone comes back.
# Other Wi-Fi networks (home) are left as they are. Works with NetworkManager (Raspberry Pi OS Bookworm and later) and
# with dhcpcd + wpa_supplicant (older Raspberry Pi OS).
#
#   bash scripts/pi_hotspot.sh "<iPhone hotspot name>"            # asks for the hotspot password
#   bash scripts/pi_hotspot.sh "<iPhone hotspot name>" 172.20.10.13   # another fixed address
#   bash scripts/pi_hotspot.sh --undo "<iPhone hotspot name>"     # remove what this added
#   bash scripts/pi_hotspot.sh --check                            # power saving, address, link quality now
#
# On the iPhone: Settings > Personal Hotspot > Maximize Compatibility ON (2.4 GHz: steadier with the Pi), and keep
# that screen open while the Pi joins the first time (a locked iPhone stops advertising the hotspot).
set -euo pipefail
IFACE=${IFACE:-wlan0}
CON=juan-hotspot
NM_POWERSAVE=/etc/NetworkManager/conf.d/juan-wifi-powersave-off.conf
UNIT=/etc/systemd/system/juan-wifi-powersave-off.service
MARK="# juan-hotspot (scripts/pi_hotspot.sh)"

uses_nm() { command -v nmcli >/dev/null && systemctl is-active --quiet NetworkManager; }

check() {
    echo "interface $IFACE:"
    iw dev "$IFACE" get power_save 2>/dev/null | sed 's/^/  /' || echo "  (iw not found: sudo apt install iw)"
    ip -4 addr show "$IFACE" | awk '/inet /{print "  address " $2}'
    iw dev "$IFACE" link 2>/dev/null | awk '/SSID|signal|tx bitrate/{print "  " $0}' || true
    ip route | awk '/default/{print "  gateway " $3}'
}

if [[ ${1:-} == --check ]]; then check; exit 0; fi

UNDO=""
if [[ ${1:-} == --undo ]]; then UNDO=1; shift; fi
SSID=${1:?usage: bash scripts/pi_hotspot.sh "<iPhone hotspot name>" [fixed address]   (or --undo / --check)}
ADDR=${2:-172.20.10.14}
[[ $ADDR =~ ^172\.20\.10\.([2-9]|1[0-4])$ ]] || { echo "the fixed address must be 172.20.10.2-14 (an iPhone hotspot's range)" >&2; exit 1; }

if [[ -n $UNDO ]]; then
    if uses_nm; then
        sudo nmcli connection delete "$CON" 2>/dev/null || true
        sudo rm -f "$NM_POWERSAVE" && sudo systemctl reload NetworkManager
    else
        sudo sed -i "/^$MARK/,/^# end juan-hotspot/d" /etc/dhcpcd.conf /etc/wpa_supplicant/wpa_supplicant.conf
        sudo systemctl disable --now juan-wifi-powersave-off.service 2>/dev/null || true
        sudo rm -f "$UNIT"
    fi
    echo "Removed: the hotspot's fixed address and the power-saving setting (they apply again after a reboot)."
    exit 0
fi

read -r -s -p "Password of the hotspot \"$SSID\": " PSK; echo
[[ ${#PSK} -ge 8 ]] || { echo "a hotspot password has at least 8 characters" >&2; exit 1; }

if uses_nm; then
    echo "NetworkManager found."
    # 1. power saving off, for every Wi-Fi connection (2 = disable)
    printf '[connection]\nwifi.powersave = 2\n' | sudo tee "$NM_POWERSAVE" >/dev/null
    sudo systemctl reload NetworkManager
    # 2 + 3. the hotspot's own connection: fixed address, first in line, retried forever
    if nmcli -t -f NAME connection show | grep -qx "$CON"; then sudo nmcli connection delete "$CON" >/dev/null; fi
    sudo nmcli connection add type wifi ifname "$IFACE" con-name "$CON" ssid "$SSID" \
        wifi-sec.key-mgmt wpa-psk wifi-sec.psk "$PSK" \
        ipv4.method manual ipv4.addresses "$ADDR/28" ipv4.gateway 172.20.10.1 ipv4.dns 172.20.10.1 \
        connection.autoconnect yes connection.autoconnect-priority 10 connection.autoconnect-retries 0 >/dev/null
    echo "Added connection \"$CON\" (nmcli connection show $CON)."
else
    echo "dhcpcd + wpa_supplicant found."
    # 1. power saving off at every boot
    sudo tee "$UNIT" >/dev/null <<EOF
[Unit]
Description=Wi-Fi power saving off (scripts/pi_hotspot.sh)
After=network.target
[Service]
Type=oneshot
ExecStart=/sbin/iw dev $IFACE set power_save off
[Install]
WantedBy=multi-user.target
EOF
    sudo systemctl daemon-reload && sudo systemctl enable --now juan-wifi-powersave-off.service
    # 2. fixed address on this network only (dhcpcd's per-SSID block); earlier blocks from this script are replaced
    sudo sed -i "/^$MARK/,/^# end juan-hotspot/d" /etc/dhcpcd.conf /etc/wpa_supplicant/wpa_supplicant.conf
    printf '%s\nssid %s\nstatic ip_address=%s/28\nstatic routers=172.20.10.1\nstatic domain_name_servers=172.20.10.1\n# end juan-hotspot\n' \
        "$MARK" "$SSID" "$ADDR" | sudo tee -a /etc/dhcpcd.conf >/dev/null
    # 3. the hotspot first (highest priority); wpa_passphrase quotes the name and hashes the password
    { echo "$MARK"; wpa_passphrase "$SSID" "$PSK" | grep -v '#psk=' | sed 's/^}$/\tpriority=10\n}/'; echo "# end juan-hotspot"; } \
        | sudo tee -a /etc/wpa_supplicant/wpa_supplicant.conf >/dev/null
    sudo wpa_cli -i "$IFACE" reconfigure >/dev/null || true
fi
sudo iw dev "$IFACE" set power_save off 2>/dev/null || true

cat <<EOF

Done. On the hotspot "$SSID" the Pi is now at $ADDR:
  dashboard   http://$ADDR:8000          (developer console: http://$ADDR:8000/dev)
  ssh         ssh <user>@$ADDR
  deploy      PI=<user>@$ADDR ./scripts/deploy_pi.sh   (from the Mac)
Wi-Fi power saving is off (now and after reboots). To check: bash scripts/pi_hotspot.sh --check
Reboot once to be sure it comes back by itself: sudo reboot  (with the hotspot screen open on the iPhone).
EOF
