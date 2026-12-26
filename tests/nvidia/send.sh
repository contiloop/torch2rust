#!/bin/bash
# SPDX-License-Identifier: BSD-3-Clause
# From the downloaded artifact directory. No repository credentials or agent forwarding.
set -euo pipefail
options=()
while getopts "i:k:" option; do
    case $option in
        i) options+=(-i "$OPTARG" -o IdentitiesOnly=yes) ;;
        k) options+=(-o "UserKnownHostsFile=$OPTARG" -o StrictHostKeyChecking=yes) ;;
        *) exit 2 ;;
    esac
done
shift "$((OPTIND - 1))"
(( $# >= 3 )) || { echo 'usage: send.sh [-i IDENTITY] [-k KNOWN_HOSTS] USER@HOST PORT MINUTES [PART ...]'; exit 2; }
host=$1 port=$2 minutes=$3
shift 3
[[ $host != -* && $host =~ ^[a-zA-Z0-9_.@:-]+$ && $port =~ ^[0-9]+$ && $minutes =~ ^[1-9][0-9]{0,2}$ ]] || exit 2
for part in "$@"; do [[ $part =~ ^[a-zA-Z0-9_.:-]+$ ]] || exit 2; done
hash=$(shasum -a 256 nvidia.tar.gz | cut -d' ' -f1)
[[ $(cat SHA256SUMS) == "$hash  nvidia.tar.gz" ]] || { echo 'wrong bundle checksum'; exit 1; }
folder=torch2rust-$hash
remote=(ssh -a ${options[@]+"${options[@]}"} -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -p "$port" "$host")
if ! "${remote[@]}" "test -f $folder/ready"; then
    "${remote[@]}" "mkdir -p $folder && cd $folder && cat >bundle && echo '$hash  bundle' | sha256sum -c - && tar -xzf bundle && rm bundle && touch ready" <nvidia.tar.gz
fi
code=0
"${remote[@]}" "cd $folder && bash tests/nvidia/run.sh $minutes $*" </dev/null || code=$?
"${remote[@]}" "cd $folder && cat results.tar.gz" >results.tar.gz.partial
tar -tzf results.tar.gz.partial
mv results.tar.gz.partial results.tar.gz
exit "$code"
