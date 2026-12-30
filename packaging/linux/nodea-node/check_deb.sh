#!/usr/bin/env bash
# Installs the headless node's Debian package on a machine running systemd
# and checks it: the unit verifies, the nodea user exists, the data and
# configuration have their owners and modes. Run as root (or with sudo).
#
#   packaging/linux/nodea-node/check_deb.sh nodea-node_<version>_amd64.deb
set -euo pipefail
DEB=$(realpath "$1")

dpkg -c "$DEB"
dpkg -I "$DEB"

# A managed configuration in place before the install: postinst gives it
# its owner and mode.
mkdir -p /etc/nodea
printf 'enrollment_token = "nde_ci_placeholder"\n' > /etc/nodea/managed.toml
chmod 0644 /etc/nodea/managed.toml

apt-get update
apt-get install -y "$DEB" 2>&1 | tee /tmp/nodea-node-install.log
# The maintainer scripts run cleanly: no adduser warning about the home.
if grep -q "^adduser: Warning" /tmp/nodea-node-install.log; then
  echo "::error::the package's install printed an adduser warning"
  exit 1
fi

systemd-analyze verify /lib/systemd/system/nodea-node.service
echo "systemd-analyze verify: OK"

getent passwd nodea
id nodea
check() {
  local path=$1 expected=$2 actual
  actual=$(stat -c '%a %U:%G' "$path")
  echo "$path: $actual"
  if [ "$actual" != "$expected" ]; then
    echo "::error::$path is $actual, expected $expected"
    exit 1
  fi
}
check /etc/nodea/managed.toml '640 root:nodea'
check /etc/nodea '750 root:nodea'
check /var/lib/nodea '750 nodea:nodea'
test -x /usr/bin/nodea-node
systemctl is-enabled nodea-node.service
grep -qx 'RestartPreventExitStatus=10' /lib/systemd/system/nodea-node.service

# It runs as the unit says (the backend here is a placeholder, so it does
# not get far).
sleep 5
systemctl status nodea-node.service --no-pager || true
journalctl -u nodea-node.service --no-pager -n 20 || true
if journalctl -u nodea-node.service --no-pager | grep -q nde_ci_placeholder; then
  echo "::error::the enrollment token is in the journal"
  exit 1
fi

apt-get remove -y nodea-node
if systemctl is-active --quiet nodea-node.service; then
  echo "::error::the service still runs after removal"
  exit 1
fi
echo "Package checks: OK"
