// Two translation units that include every header, linked together: a non-inline definition in a header fails the link.
#include <pageencode/pageencode.hpp>
int odr_b();
int main() { return odr_b(); }
