/* SPDX-License-Identifier: BSD-3-Clause */
#include <sys/wait.h>
#include <unistd.h>

#include "check.h"

static void warning(const char* category, const char* message, void* context) {
    EXPECT(strcmp(category, "UserWarning") == 0);
    EXPECT(strstr(message, "std(): degrees of freedom") == message);
    ++*(int*)context;
    OK(t2r_set_warning_handler(NULL, NULL));
}

int main(void) {
    int count = 0;
    t2r_tensor *input = floats((float[]){1}, 1, 1), *result = NULL;
    OK(t2r_set_warning_handler(warning, &count));
    pid_t child = fork();
    EXPECT(child >= 0);
    if (child == 0) {
        alarm(10);
        OK(t2r_std(input, 1, &result));
        t2r_tensor_free(result);
        _exit(count == 1 ? 0 : 1);
    }
    int status;
    EXPECT(waitpid(child, &status, 0) == child);
    EXPECT(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    OK(t2r_std(input, 1, &result));
    t2r_tensor_free(result);
    OK(t2r_std(input, 1, &result));
    EXPECT(count == 1);
    t2r_tensor_free(result);
    t2r_tensor_free(input);
    return 0;
}
