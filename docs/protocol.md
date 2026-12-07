# resvd protocol

`resvd` registers the name `resv` with `name_attach()`. Clients connect with
`name_open("resv", 0)` and use synchronous `MsgSend`. Most applications should
use the client library (`runtime/include/resv_client.h`) rather than this
protocol directly; it splits large batches into separate messages and hides
the message layout.

Definitions live in `runtime/include/resv_proto.h`. Structures go over the wire
as-is (native layout), so client and server must be built for the same
architecture. That always holds for local message passing.

## Framing

Every request starts with:

| field      | type     | meaning                                   |
|------------|----------|-------------------------------------------|
| `type`     | uint16   | `RESV_MSG_*` (0x1400 and up, above the QNX I/O range) |
| `version`  | uint16   | `RESV_PROTO_VERSION` (1)                  |
| `instance` | int32    | target instance id (ignored by CREATE/LIST/HELLO) |
| `count`    | uint32   | number of sample rows in the payload      |
| `flags`    | uint32   | request-specific                          |

Every reply starts with `resv_rep_hdr`: `status` (0 = ok, otherwise a
`resv_status` or `RESV_E*` code), `instance`, `count`, and a `value` double.
Payload arrays are packed `double`s. No message may exceed `RESV_MAX_MSG`
(128 KiB).

## Messages

| type | request payload | reply payload |
|------|-----------------|---------------|
| `HELLO` | none | `resv_rep_hello` (protocol version, limits) |
| `CREATE` | `resv_req_create`: `resv_config` + 32-byte name | `instance` = new id |
| `DESTROY` | none | none |
| `RESET` | none | zeroes reservoir state and running statistics |
| `TRAIN_BEGIN` | none | none |
| `TRAIN` | `count` rows of inputs `u[count*nin]`, then targets `y[count*nout]` | none |
| `TRAIN_FINISH` | none | `value` = ridge solve time in ms |
| `RUN` | `count` rows `u[count*nin]`; with `RESV_RUN_TRUTH`, then `truth[count*nout]` | `y[count*nout]` |
| `REPORT` | `resv_req_report`: metric key + value, or empty key + status text | none |
| `STATS` | none | `resv_stats` |
| `LIST` | none | `count` × int32 instance ids |
| `PERSONAL` | `resv_req_value`; `flags` = `RESV_PERS_*` (see `resv_proto.h`). With `LEARN_ON`, `value` > 0 sets the weight of each sample collected from then on | `value` = solve time in ms (REFIT, POOL) |
| `INBOX` | none | `count` 0 or 1, then one queued dashboard command (96 bytes) |
| `SAVE`, `LOAD` | `resv_req_name` | none |
| `OUTSTATS` | none | `count` = nout, then `n[nout]`, `mu[nout*nout]`, `S[nout*nout]`: for the installed readout and the pooled problem of the last `POOL` solve (one-hot targets), the weight of each class, the class means of the outputs (row = class) and the pooled within-class covariance of the outputs. Used for a distance-to-nearest-class rejection score. |

`RUN` flags:
- `RESV_RUN_TRUTH`: the request carries ground truth. resvd uses it for the
  running RMSE/NRMSE and the live view.
- `RESV_RUN_FREE`, `RESV_RUN_EVENT`, `RESV_RUN_ALERT`: markers for the live
  view only (closed-loop input, a ground-truth event, the client's detector
  alarming). They do not change the computation.

`REPORT` with key `view` tells the dashboard how to draw an instance
(0 forecast, 1 classification, 2 event detection, 3 multichannel anomaly).
Latency percentiles in `STATS` are exact over the last 1024 `RUN` calls.

## Lifecycle and ownership

- Each instance records the connection that created it (its `scoid`). When that
  client disconnects or dies, the instance is marked *detached* but stays
  available, so its results remain visible. Detached instances are removed
  explicitly, or evicted oldest-first when the table (16 slots) is full.
- Operations on one instance are serialized. Different instances run in
  parallel on resvd's receive threads (`-t`, default 4).
- QNX message passing raises the receiving thread to the sender's priority, so
  a `SCHED_FIFO` client is served at its own priority.

## Timing semantics

`resv_stats.lat_*` is the time spent inside the engine per sample, measured
around the `RUN` batch and divided by `count`. It excludes IPC. The demos also
report the client-side round trip (`rtt_mean_us`, `rtt_max_us`), which
includes message passing and scheduling.
