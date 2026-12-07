#include "resv_client.h"

const char *resvc_strerror(int code)
{
    switch (code) {
    case RESV_ENOENT: return "no such instance";
    case RESV_EFULL:  return "table full";
    case RESV_EPROTO: return "protocol error";
    case RESV_EIO:    return "cannot reach resvd";
    default:          return resv_status_str((resv_status)code);
    }
}
