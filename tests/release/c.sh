#!/bin/sh
# SPDX-License-Identifier: BSD-3-Clause
#
#     c.sh <archive>
#
# Unpacks an archive with the libraries for C and follows it as its users do: the first program of the header with
# the commands below it, and then every command of the README. It needs a C compiler and awk.
set -eu
archive=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
name=$(basename "$archive" .tar.gz)
case $(uname) in Darwin) system=macOS ;; *) system=Linux ;; esac

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
tar -xzf "$archive"
cd "$name"
cc --version | head -1

echo "== the header"
# The program and the commands are the indented lines of the first comment.
awk '/^\/\*==/ { inside = 1; next } /==\*\/$/ { exit } inside && sub(/^ \*     /, "")' include/torch2rust.h > first
awk '{ print } /^}$/ { exit }' first > program.c
# Without the prefix with the system, and in one line.
awk 'found; /^}$/ { found = 1 }' first | awk '{ if (sub(/\\$/, "")) printf "%s", $0; else print }' |
    sed -n -e 's/^cc /cc /p' -e "s/^$system: //p" | sed "s|DIR|$PWD|g" > commands
[ "$(wc -l < commands)" -eq 2 ]
while read -r command; do
    echo "$command"
    rm -f program
    eval "$command"
    [ "$(./program | tr '\n' ' ')" = "7 10 15 22 " ]
done < commands

echo "== the README"
# The blocks of commands, without those for the other system.
awk -v here="$system" '
    /^On macOS:$/ { skip = here != "macOS" }
    /^On Linux:$/ { skip = here != "Linux" }
    /^```sh$/ { inside = !skip; next }
    /^```$/ { inside = 0; next }
    inside' README.md > commands
cat commands
sh -eu commands | tee output
[ "$(grep -c accuracy output)" -eq 2 ]
grep accuracy output | sed 's/.*accuracy \([0-9.]*\) %.*/\1/' | awk '{ if ($1 <= 90) exit 1 }'
