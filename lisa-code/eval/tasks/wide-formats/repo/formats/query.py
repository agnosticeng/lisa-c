def parse_query(text):
    r"""Parse a URL query into nested data: "a=1&b[]=2&b[]=3&c[x][y]=4" -> {"a": "1", "b": ["2", "3"], "c": {"x": {"y": "4"}}}.

    Values are str. + is a space and %XX bytes are UTF-8, in names and values, decoded after the split on &, = and
    brackets. A part without = has the value ""; empty parts are skipped; a leading ? is dropped. name[] appends to a
    list, name[key] sets a key of a dict. A plain name given twice keeps the last value. ValueError when a name is used in
    two ways (a value and a list, a list and a dict...), for a bad %, for bytes that are not UTF-8 and for an unbalanced bracket."""
    raise NotImplementedError
