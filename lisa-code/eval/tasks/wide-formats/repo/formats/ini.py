def parse_ini(text):
    r"""Parse an INI text into {section: {key: value}}.

    Keys before the first section go to the section "". Spaces around names, keys and values are dropped. A line whose
    first character that is not a space is ; or # is a comment; these characters elsewhere belong to the value. A key is
    followed by = or :, whichever comes first; a key without either has the value None. Keys are lower case, section names
    keep their case. A line that starts with a space or a tab and is not empty continues the value above: it is joined to
    it with "\n", stripped. A repeated section goes on with the first; a repeated key replaces the value. ValueError, with
    the line number in the message, for a section without ], or a continuation with no key above it."""
    raise NotImplementedError
