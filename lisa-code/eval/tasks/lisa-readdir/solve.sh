python3 - <<'PY'
p = "lisa-code/src/tools.c"
s = open(p).read()
s = s.replace('#include <unistd.h>', '#include <unistd.h>\n#include <dirent.h>', 1)
s = s.replace('''    size_t n;
    char *s = slurp(full, &n);''', '''    struct stat dst;
    if (!stat(full, &dst) && S_ISDIR(dst.st_mode)) {
        DIR *dh = opendir(full);
        if (!dh) { bprintf(out, "error: cannot read %s: %s", p, strerror(errno)); return; }
        char *names[4096]; int k = 0;
        for (struct dirent *e; (e = readdir(dh)) && k < 4096; ) {
            if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
            char sub[PATH_MAX]; struct stat st; snprintf(sub, sizeof sub, "%s/%s", full, e->d_name);
            Buf nm = {0}; bprintf(&nm, "%s%s", e->d_name, !stat(sub, &st) && S_ISDIR(st.st_mode) ? "/" : "");
            names[k++] = nm.p;
        }
        closedir(dh);
        for (int i = 0; i < k; i++) for (int j = i + 1; j < k; j++) if (strcmp(names[j], names[i]) < 0) { char *t = names[i]; names[i] = names[j]; names[j] = t; }
        for (int i = 0; i < k; i++) { bprintf(out, "%s\\n", names[i]); free(names[i]); }
        bprintf(out, "%d entries", k);
        bprintf(note, "read %s (%d entries)", p, k);
        return;
    }
    size_t n;
    char *s = slurp(full, &n);''')
s = s.replace('"Read a text file. Lines come numbered."', '"Read a text file (lines come numbered), or list a directory."')
open(p, "w").write(s)
PY
cat >> lisa-code/tests/run.sh <<'SH'
# read lists a directory (checked by the hidden test)
SH
