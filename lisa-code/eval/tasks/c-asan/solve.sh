python3 - <<'PY'
s = open("sb.c").read()
s = s.replace("if (s->len + extra < s->cap) return;\n    while (s->len + extra > s->cap) s->cap *= 2;",
              "if (s->len + extra + 1 <= s->cap) return;\n    while (s->len + extra + 1 > s->cap) s->cap *= 2;")
s = s.replace("char *tmp = malloc(16);\n    sprintf(tmp, \"%ld\", v);\n    sb_append(s, tmp);", "char tmp[32];\n    snprintf(tmp, sizeof tmp, \"%ld\", v);\n    sb_append(s, tmp);")
open("sb.c", "w").write(s)
PY
