// Modified by sindre_bind on 2026-12-01 for Python integration; see UPSTREAM.md.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include "MRFEnergy.h"

#include <stdexcept>


void DefaultErrorFn(const char* msg)
{
    throw std::runtime_error(msg);
}
