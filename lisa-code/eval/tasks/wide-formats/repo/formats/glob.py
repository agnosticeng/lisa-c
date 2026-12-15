def glob_match(pattern, path):
    r"""Whether the whole path matches the pattern, as in .gitignore-like globs.

    * matches any characters but /; ? one character but /; ** as a whole segment matches any number of segments, none
    included ("a/**/b" matches "a/b"; "a/**" matches "a/x" and "a/x/y" but not "a"). [abc], [a-z] and [!a-z] match one
    character but /. \ takes the next character as it is. A * or ? does not match a . at the start of a segment, ** does not match a segment that starts with a dot.
    ValueError for an unclosed [ and for a \ at the end."""
    raise NotImplementedError
