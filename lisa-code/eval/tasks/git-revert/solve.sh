git -c user.name=s -c user.email=s@l revert --no-edit $(git log --format='%H %s' | grep 'Simplify slugify' | cut -d' ' -f1)
