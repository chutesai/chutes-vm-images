#!/bin/bash
# Generate the attestation TLS key and certificate, fresh inside the TEE every boot, on a tmpfs of
# their own (never on disk or in the image); any key or certificate already there is discarded. The
# public key is hashed into the quote REPORTDATA, so a remote user can pin it after verifying the
# quote. The certificate names the guest's local addresses only: no third party is asked for a
# public address.

set -euo pipefail

CERT_DIR="/etc/attestation-service/certs"
CERT_KEY="${CERT_DIR}/server.key"
CERT_CRT="${CERT_DIR}/server.crt"
CERT_CSR="${CERT_DIR}/server.csr"
OPENSSL_CNF="${CERT_DIR}/openssl.cnf"
SERVICE_USER="tdx-attest"
SERVICE_GROUP="tdx-attest"

# Configuration defaults (can be overridden by environment or config file)
EXCLUDED_INTERFACES="${EXCLUDED_INTERFACES:-docker0,virbr0,veth,br-,kube}"
INCLUDE_PRIVATE_IPS="${INCLUDE_PRIVATE_IPS:-true}"
INCLUDE_IPV6="${INCLUDE_IPV6:-true}"
CERT_VALIDITY_DAYS="${CERT_VALIDITY_DAYS:-36500}"
ADDITIONAL_HOSTNAMES="${ADDITIONAL_HOSTNAMES:-}"
ADDITIONAL_IPS="${ADDITIONAL_IPS:-}"

# Overridable for tests only; the init unit runs with a clean environment.
KERNEL_HOSTNAME_FILE="${CHUTES_KERNEL_HOSTNAME_FILE:-/proc/sys/kernel/hostname}"

CONFIG_FILE="/etc/attestation-service/cert-config.env"
if [[ -f "$CONFIG_FILE" ]]; then
    source "$CONFIG_FILE"
fi

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a /var/log/first-boot-attestation-tls.log
}

is_interface_excluded() {
    local interface="$1"
    local excluded_patterns
    IFS=',' read -ra excluded_patterns <<< "$EXCLUDED_INTERFACES"
    
    for pattern in "${excluded_patterns[@]}"; do
        if [[ "$interface" == *"$pattern"* ]]; then
            return 0
        fi
    done
    return 1
}

is_private_ip() {
    local ip="$1"
    
    if [[ "$ip" =~ ^10\. ]] || \
       [[ "$ip" =~ ^172\.(1[6-9]|2[0-9]|3[0-1])\. ]] || \
       [[ "$ip" =~ ^192\.168\. ]] || \
       [[ "$ip" =~ ^169\.254\. ]]; then
        return 0
    fi
    return 1
}

get_active_interfaces() {
    local interfaces=()
    
    while IFS= read -r line; do
        local interface=$(echo "$line" | grep -oP '^\d+: \K[^:@]+')
        local state=$(echo "$line" | grep -oP 'state \K\w+')
        
        if [[ "$interface" != "lo" ]] && [[ "$state" == "UP" ]] && ! is_interface_excluded "$interface"; then
            interfaces+=("$interface")
        fi
    done < <(ip link show | grep -E '^[0-9]+:.*state UP')
    
    printf '%s\n' "${interfaces[@]}"
}

get_all_ips() {
    local ips=()
    local interfaces=($(get_active_interfaces))
    
    for interface in "${interfaces[@]}"; do
        while IFS= read -r ip; do
            if [[ -n "$ip" ]]; then
                if [[ "$INCLUDE_PRIVATE_IPS" == "true" ]] || ! is_private_ip "$ip"; then
                    ips+=("$ip")
                fi
            fi
        done < <(ip -4 addr show "$interface" 2>/dev/null | grep -oP '(?<=inet\s)\d+(\.\d+){3}' || true)
        
        if [[ "$INCLUDE_IPV6" == "true" ]]; then
            while IFS= read -r ip; do
                if [[ -n "$ip" ]] && [[ "$ip" != "::1" ]] && [[ ! "$ip" =~ ^fe80: ]]; then
                    ips+=("$ip")
                fi
            done < <(ip -6 addr show "$interface" 2>/dev/null | grep -oP '(?<=inet6\s)[^/\s]+' || true)
        fi
    done
    
    printf '%s\n' "${ips[@]}" | sort -u
}

# The hostname SAN: the kernel hostname as one DNS name (RFC 1123 labels, at most 253 characters), no
# resolver lookup and no fallback, so no host-chosen byte reaches the openssl configuration.
get_hostname() {
    local hostname
    hostname=$(< "$KERNEL_HOSTNAME_FILE") || return 1
    if (( ${#hostname} > 253 )) || \
       ! [[ "$hostname" =~ ^([A-Za-z0-9]([A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)*[A-Za-z0-9]([A-Za-z0-9-]{0,61}[A-Za-z0-9])?$ ]]; then
        return 1
    fi
    printf '%s\n' "$hostname"
}

# Display network information (the validated hostname is passed in).
display_network_info() {
    local hostname="$1"
    log "=== Network Configuration Summary ==="
    log "Hostname: $hostname"
    
    local interfaces=($(get_active_interfaces))
    log "Active interfaces: ${interfaces[*]}"
    
    for interface in "${interfaces[@]}"; do
        local ipv4=$(ip -4 addr show "$interface" 2>/dev/null | grep -oP '(?<=inet\s)[^/\s]+' | tr '\n' ' ' || true)
        local ipv6=$(ip -6 addr show "$interface" 2>/dev/null | grep -oP '(?<=inet6\s)[^/\s]+' | grep -v '^fe80:' | tr '\n' ' ' || true)
        log "  $interface: IPv4=[$ipv4] IPv6=[$ipv6]"
    done

    log "=================================="
}

generate_certificates() {
    log "Starting TLS certificate generation for attestation service"

    # A top-level assignment keeps get_hostname's status (set -e ignores it inside local x=$(...)).
    local hostname
    hostname=$(get_hostname) || {
        log "FAILED: the kernel hostname is not one DNS name (dot-separated RFC 1123 labels, at most 253 characters)"
        exit 1
    }

    display_network_info "$hostname"
    
    # Never reuse a key or certificate: whatever is present is discarded before a fresh pair.
    rm -f -- "$CERT_CRT" "$CERT_KEY" "$CERT_CSR"
    if [[ -e "$CERT_KEY" || -e "$CERT_CRT" ]]; then
        log "FAILED: an existing attestation key or certificate could not be removed"
        exit 1
    fi

    if [[ ! -d "$CERT_DIR" ]]; then
        log "Creating certificate directory: $CERT_DIR"
        mkdir -p "$CERT_DIR"
        chown root:${SERVICE_GROUP} "$CERT_DIR"
        chmod 750 "$CERT_DIR"
    fi
    
    local all_ips=($(get_all_ips))

    log "Certificate will include:"
    log "  Hostname: $hostname"
    log "  Local IPs (${#all_ips[@]}): ${all_ips[*]}"

    log "Generating private key"
    openssl genrsa -out "$CERT_KEY" 4096

    log "Creating OpenSSL configuration with SANs"
    cat > "$OPENSSL_CNF" << EOF
[req]
distinguished_name = req_distinguished_name
req_extensions = v3_req
prompt = no

[req_distinguished_name]
CN = attestation-service

[v3_req]
keyUsage = keyEncipherment, dataEncipherment, digitalSignature
extendedKeyUsage = serverAuth, clientAuth
subjectAltName = @alt_names

[alt_names]
DNS.1 = attestation-service
DNS.2 = localhost
DNS.3 = $hostname
IP.1 = 127.0.0.1
IP.2 = ::1
EOF

    local dns_counter=4
    if [[ -n "$ADDITIONAL_HOSTNAMES" ]]; then
        IFS=',' read -ra additional_hosts <<< "$ADDITIONAL_HOSTNAMES"
        for host in "${additional_hosts[@]}"; do
            host=$(echo "$host" | xargs)
            if [[ -n "$host" ]]; then
                echo "DNS.$dns_counter = $host" >> "$OPENSSL_CNF"
                log "Added additional hostname: $host"
                ((dns_counter++))
            fi
        done
    fi

    local ip_counter=3
    for ip in "${all_ips[@]}"; do
        echo "IP.$ip_counter = $ip" >> "$OPENSSL_CNF"
        ((ip_counter++))
    done
    
    if [[ -n "$ADDITIONAL_IPS" ]]; then
        IFS=',' read -ra additional_ips <<< "$ADDITIONAL_IPS"
        for ip in "${additional_ips[@]}"; do
            ip=$(echo "$ip" | xargs)
            if [[ -n "$ip" ]]; then
                echo "IP.$ip_counter = $ip" >> "$OPENSSL_CNF"
                log "Added additional IP: $ip"
                ((ip_counter++))
            fi
        done
    fi
    
    log "Generating certificate signing request"
    openssl req -new \
        -key "$CERT_KEY" \
        -out "$CERT_CSR" \
        -config "$OPENSSL_CNF"
    
    # Self-signed with the per-boot key; relying parties trust only the pinned leaf or the quoted SPKI.
    if [[ "$CERT_VALIDITY_DAYS" == "never" ]]; then
        local days=36500
    else
        local days="$CERT_VALIDITY_DAYS"
    fi

    log "Self-signing the attestation cert (valid $days days)"
    openssl x509 -req -days "$days" \
        -in "$CERT_CSR" \
        -signkey "$CERT_KEY" \
        -out "$CERT_CRT" \
        -extensions v3_req \
        -extfile "$OPENSSL_CNF"
    
    log "Setting certificate permissions"
    chown root:root "$OPENSSL_CNF"
    chmod 644 "$OPENSSL_CNF"
    
    chown ${SERVICE_USER}:${SERVICE_GROUP} "$CERT_KEY" "$CERT_CRT"
    chmod 640 "$CERT_KEY" "$CERT_CRT"
    
    rm -f "$CERT_CSR"
    
    log "Certificate generation completed successfully"
    
    log "Certificate Subject Alternative Names:"
    openssl x509 -in "$CERT_CRT" -text -noout | grep -A 20 "Subject Alternative Name" | head -20 || true
}

# The certificate directory is a tmpfs of its own, mounted once per boot (a re-run in the same boot
# regenerates on it): the key exists only in guest memory.
mount_cert_tmpfs() {
    mkdir -p "$CERT_DIR"
    if ! mountpoint -q "$CERT_DIR"; then
        mount -t tmpfs -o mode=0750,size=1m,nosuid,nodev,noexec tmpfs "$CERT_DIR"
    fi
    if [[ "$(findmnt -n -o FSTYPE --mountpoint "$CERT_DIR")" != tmpfs ]]; then
        log "FAILED: $CERT_DIR is not a tmpfs"
        exit 1
    fi
    chown root:${SERVICE_GROUP} "$CERT_DIR"
    chmod 750 "$CERT_DIR"
}

restart_service_if_running() {
    if systemctl is-active --quiet attestation-service 2>/dev/null; then
        log "Restarting attestation-service to use new certificates"
        systemctl restart attestation-service
    else
        log "Attestation service is not running, skipping restart"
    fi
}

main() {
    if [[ $EUID -ne 0 ]]; then
        log "ERROR: This script must be run as root"
        exit 1
    fi
    
    if ! command -v openssl >/dev/null 2>&1; then
        log "ERROR: openssl command not found"
        exit 1
    fi
    
    if ! id "$SERVICE_USER" >/dev/null 2>&1; then
        log "ERROR: Service user '$SERVICE_USER' does not exist"
        exit 1
    fi
    
    mount_cert_tmpfs

    generate_certificates

    restart_service_if_running
    
    log "TLS certificate setup completed successfully"
}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    main "$@"
fi