def parse_duration(text):
    r"""Parse a duration such as "1h30m", "2d 4h" or "1.5h" into whole seconds (int).

    Units: w, d, h, m, s, each at most once and from the largest to the smallest; spaces are allowed between the parts and
    around, not between a number and its unit. Only the last part may have a decimal fraction, and the total must be a
    whole number of seconds, computed exactly (no float error: "0.1h" is 360). A leading - negates the whole. ValueError for anything else,
    the empty text, a missing unit and a number without digits on both sides of the dot included."""
    raise NotImplementedError
