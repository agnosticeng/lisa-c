def in_range(version, spec):
    r"""Whether a semantic version (2.0.0 rules) satisfies a range.

    spec: alternatives separated by ||, each a list of comparators separated by spaces that must all hold. Comparators:
    =1.2.3 or 1.2.3, >, >=, <, <=, ^1.2.3 (no change of the left-most non-zero number), ~1.2.3 (same major and minor),
    1.2.x, 1.x and * (any). Precedence follows semver: 1.0.0-alpha < 1.0.0-alpha.1 < 1.0.0-beta < 1.0.0-beta.2 < 1.0.0-beta.11 < 1.0.0-rc.1 < 1.0.0; build
    metadata (+...) is ignored. A version with a pre-release only satisfies an alternative when one of its comparators has a
    pre-release on the same major.minor.patch. ValueError for a version or a spec that is not valid."""
    raise NotImplementedError
