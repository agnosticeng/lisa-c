# Writes a GGUF header that declares an architecture (all lisa reads of a model before loading it).
import struct, sys
path, arch = sys.argv[1], sys.argv[2]
key = b"general.architecture"
with open(path, "wb") as f:
    f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", len(key)) + key)
    f.write(struct.pack("<IQ", 8, len(arch)) + arch.encode())
