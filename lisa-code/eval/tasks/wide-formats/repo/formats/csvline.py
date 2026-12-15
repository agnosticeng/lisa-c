def parse_csv(text, sep=","):
    r"""Parse a CSV text into a list of rows, each a list of str.

    Fields are separated by sep. A field that starts with " ends at the next single "; inside it "" is one ", and sep and
    line ends are kept as they are. Lines end with \n or \r\n; a last line end adds no row; an empty line is the row [""].
    Spaces are kept. ValueError when a quoted field is not closed, or is followed by anything but sep or a line end."""
    raise NotImplementedError
