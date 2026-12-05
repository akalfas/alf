#!/usr/bin/env bash
# Sets up 100% local LAN HTTPS for Mac + iPhone Safari with zero external tunnels.
# Uses `mkcert` if installed, or falls back automatically to macOS built-in `openssl`
# generating an Apple iOS-compliant (<= 825 days, SAN + serverAuth) local Root CA & cert.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CERT_DIR="$ROOT_DIR/web/.certs"
mkdir -p "$CERT_DIR"

LAN_IP="$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || true)"
RAW_HOST="$(scutil --get LocalHostName 2>/dev/null || hostname -s)"
BONJOUR_HOST="$(echo "$RAW_HOST" | tr '[:upper:]' '[:lower:]').local"

if command -v mkcert >/dev/null 2>&1; then
  echo "[Alf Local HTTPS] Found mkcert — installing Root CA & generating leaf cert..."
  mkcert -install || true
  DOMAINS=("localhost" "127.0.0.1" "::1" "$BONJOUR_HOST")
  if [[ -n "$LAN_IP" ]]; then
    DOMAINS+=("$LAN_IP")
  fi
  mkcert \
    -cert-file "$CERT_DIR/cert.pem" \
    -key-file "$CERT_DIR/key.pem" \
    "${DOMAINS[@]}"
  CA_FILE="$(mkcert -CAROOT)/rootCA.pem"
else
  echo "[Alf Local HTTPS] Generating Apple-compliant local Root CA & TLS cert via built-in OpenSSL..."
  CA_KEY="$CERT_DIR/alf-local-rootCA-key.pem"
  CA_FILE="$CERT_DIR/alf-local-rootCA.pem"

  if [[ ! -f "$CA_FILE" || ! -f "$CA_KEY" ]]; then
    CNF_CA="$CERT_DIR/openssl-ca.cnf"
    cat > "$CNF_CA" <<EOF
[req]
distinguished_name = dn
x509_extensions = v3_ca
prompt = no

[dn]
O = Alf Local Dev CA
CN = Alf Local Dev Root CA ($(hostname -s))

[v3_ca]
subjectKeyIdentifier = hash
authorityKeyIdentifier = keyid:always,issuer
basicConstraints = critical, CA:TRUE, pathlen:0
keyUsage = critical, digitalSignature, cRLSign, keyCertSign
EOF
    openssl req -x509 -new -nodes -newkey rsa:2048 \
      -keyout "$CA_KEY" -sha256 -days 3650 \
      -out "$CA_FILE" -config "$CNF_CA" >/dev/null 2>&1
    rm -f "$CNF_CA"
  fi

  SAN_LIST="DNS:localhost,DNS:${BONJOUR_HOST},IP:127.0.0.1"
  if [[ -n "$LAN_IP" ]]; then
    SAN_LIST="${SAN_LIST},IP:${LAN_IP}"
  fi

  CNF_LEAF="$CERT_DIR/openssl-leaf.cnf"
  cat > "$CNF_LEAF" <<EOF
[req]
distinguished_name = dn
req_extensions = v3_leaf
prompt = no

[dn]
O = Alf Local Dev
CN = ${BONJOUR_HOST}

[v3_leaf]
basicConstraints = critical, CA:FALSE
keyUsage = critical, digitalSignature, keyEncipherment
extendedKeyUsage = serverAuth
subjectAltName = ${SAN_LIST}
EOF

  CSR_FILE="$CERT_DIR/leaf.csr"
  openssl req -new -nodes -newkey rsa:2048 \
    -keyout "$CERT_DIR/key.pem" \
    -out "$CSR_FILE" \
    -config "$CNF_LEAF" >/dev/null 2>&1

  # Apple iOS strictly requires TLS leaf certificate validity <= 825 days!
  openssl x509 -req -in "$CSR_FILE" \
    -CA "$CA_FILE" -CAkey "$CA_KEY" -CAcreateserial \
    -out "$CERT_DIR/cert.pem" \
    -days 820 -sha256 \
    -extensions v3_leaf -extfile "$CNF_LEAF" >/dev/null 2>&1

  rm -f "$CSR_FILE" "$CNF_LEAF" "$CERT_DIR/alf-local-rootCA.srl"

  # Also add to user's macOS login keychain (no sudo required!) so Mac Safari/Chrome trust it
  security add-trusted-cert -r trustRoot \
    -k "$HOME/Library/Keychains/login.keychain-db" \
    "$CA_FILE" >/dev/null 2>&1 || true
fi

echo ""
echo "=================================================================="
echo " Local HTTPS certificates ready in web/.certs/"
echo "=================================================================="
echo ""
echo "1) One-time iPhone trust (~45 seconds, works on local Wi-Fi forever):"
echo "   - AirDrop this Root CA file to your iPhone:"
echo "       $CA_FILE"
echo "   - On iPhone: Settings -> Profile Downloaded -> Install"
echo "   - On iPhone: Settings -> General -> About -> Certificate Trust Settings"
echo "                -> toggle ON full trust for 'Alf Local Dev Root CA' (or mkcert)"
echo ""
echo "2) Start local HTTPS dev server:"
echo "   cd web && npm run dev:https"
echo ""
echo "3) Open on iPhone (same Wi-Fi, zero external tunnel):"
if [[ -n "$LAN_IP" ]]; then
  echo "   https://$LAN_IP:5173/"
fi
echo "   https://$BONJOUR_HOST:5173/"
echo ""
