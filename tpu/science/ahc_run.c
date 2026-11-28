/* ahc_run: the trusted timer inside an AHC case sandbox (GNU time's role in ALE-Bench).
 *
 *   ahc_run STATS_FD KILL_MS -- PROGRAM [ARGS...]
 *
 * Forks PROGRAM (stdin/stdout/stderr inherited, STATS_FD closed in the child), kills it with SIGKILL
 * if it is still running KILL_MS milliseconds after the fork (the hard wall limit), waits for it and
 * writes one JSON line to STATS_FD: CPU seconds (user + system), wall seconds from fork to exit,
 * peak RSS in KiB, how it ended, and whether the wall timer killed it. Limits (affinity, rlimits)
 * are inherited from the caller.
 * Measuring here excludes the sandbox's own start-up from wall and CPU time, and the peak RSS is
 * the program's, not the forked grader's.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <sys/time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static volatile pid_t child = 0;
static volatile sig_atomic_t timed_out = 0;

static void on_alarm(int sig) {
    (void)sig;
    if (child > 0) {
        timed_out = 1;
        kill(child, SIGKILL);
    }
}

int main(int argc, char **argv) {
    if (argc < 5 || strcmp(argv[3], "--") != 0) {
        fprintf(stderr, "usage: ahc_run STATS_FD KILL_MS -- PROGRAM [ARGS...]\n");
        return 2;
    }
    int fd = atoi(argv[1]);
    long kill_ms = atol(argv[2]);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_alarm;
    sigaction(SIGALRM, &sa, NULL);
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    pid_t pid = fork();
    if (pid < 0) {
        dprintf(fd, "{\"error\":\"fork: %s\"}\n", strerror(errno));
        return 3;
    }
    if (pid == 0) {
        close(fd);
        execv(argv[4], argv + 4);
        _exit(127);
    }
    child = pid;
    struct itimerval timer;
    memset(&timer, 0, sizeof timer);
    timer.it_value.tv_sec = kill_ms / 1000;
    timer.it_value.tv_usec = (kill_ms % 1000) * 1000;
    setitimer(ITIMER_REAL, &timer, NULL);
    int status = 0;
    struct rusage usage;
    while (wait4(pid, &status, 0, &usage) < 0) {
        if (errno != EINTR) {
            dprintf(fd, "{\"error\":\"wait4: %s\"}\n", strerror(errno));
            return 3;
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double cpu = usage.ru_utime.tv_sec + usage.ru_utime.tv_usec / 1e6 + usage.ru_stime.tv_sec + usage.ru_stime.tv_usec / 1e6;
    double wall = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    dprintf(fd, "{\"cpu\":%.6f,\"wall\":%.6f,\"maxrss_kib\":%ld,\"exited\":%d,\"code\":%d,\"signal\":%d,\"killed\":%d}\n",
            cpu, wall, usage.ru_maxrss, WIFEXITED(status) ? 1 : 0, WIFEXITED(status) ? WEXITSTATUS(status) : -1,
            WIFSIGNALED(status) ? WTERMSIG(status) : 0, (int)timed_out);
    return 0;
}
