#!/usr/bin/env bash
# after_both.sh ADDRESS FOLDER   As $W/after-NAME-N.sh: after.sh, then the same decode steps traced (steps_trace.sh).
g=$(dirname "$(readlink -f "$0")"); "$g/after.sh" "$@"; "$g/steps_trace.sh" "$@"
