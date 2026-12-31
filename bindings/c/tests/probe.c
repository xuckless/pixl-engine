// The README's first call: what a file is, printed as JSON.
#include "../include/pixl.h"
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    char request[1024];
    if (argc != 2 || snprintf(request, sizeof request, "{\"source\":{\"Path\":\"%s\"}}", argv[1]) >= (int)sizeof request)
        return 2;
    PixlReply *reply = pixl_call("probe", (const uint8_t *)request, strlen(request), NULL, 0);
    size_t len;
    const uint8_t *json = pixl_reply_json(reply, &len);
    printf("%.*s\n", (int)len, (const char *)json); // the report, or which field to change
    bool ok = pixl_reply_ok(reply);
    pixl_reply_free(reply);
    return ok ? 0 : 1;
}
