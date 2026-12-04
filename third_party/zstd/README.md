# Zstd 1.6.0

This bundle uses the upstream single-file generator and the patch in `patches/v1.6.0.patch`. The patch removes
diagnostic output, compiler pragmas, and an unused OpenMP block for the embedded build. The upstream release is
v1.6.0 at `916e8e70b33317d469a41ee837e47317807815c8`. [Zstandard upstream](https://github.com/facebook/zstd)

Pass a checkout at that commit or the official release archive to regenerate the bundle. The generator requires
Python 3.8 or newer.

```bash
bash third_party/zstd/update.sh /path/to/v1.6.0.tar.gz
```

The script checks the SHA-256 of the three files before it replaces anything.

Zstd is by Meta Platforms, Inc. and contributors, dual-licensed BSD ([license](ZSTD_BSD_LICENSE.txt)) or GPLv2
([license](ZSTD_GPL2_LICENSE.txt)); it includes xxHash ([license](xxHash_LICENSE.txt)).

The amalgamation also includes Yuta Mori's [libdivsufsort](https://github.com/y-256/libdivsufsort). Its [MIT notice](divsufsort_LICENSE.txt) is reproduced from the bundled source. Keep the applicable notices with binary redistributions.
