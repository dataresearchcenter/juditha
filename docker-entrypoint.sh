#!/bin/bash
# Runs JUDITHA_RPC_PROCESSES copies of `juditha "$@"` on the same port: gRPC
# binds with SO_REUSEPORT, so the kernel spreads client connections over them.
# Processes, not threads, because extract is bound by the GIL.

trap 'kill $(jobs -p) 2>/dev/null' TERM INT

for _ in $(seq "${JUDITHA_RPC_PROCESSES:-4}"); do
    juditha "$@" &
done

# One process exiting stops the container, so that it gets restarted.
wait -n
status=$?
kill $(jobs -p) 2>/dev/null
wait
exit $status
