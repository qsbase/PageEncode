// PageEncode: per page of a flat numeric column, the value encoding that minimizes time + alpha x bytes, picked by a
// model; encoders and decoders for every candidate. See docs/API.md.
#pragma once
#include "types.hpp"
#include "model.hpp"
#include "encoder.hpp"
#include "decoder.hpp"
#include "hybrid.hpp"
