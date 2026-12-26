# Build the Synapse node helper for the Triton Gaudi2 path.
#
#     make            # -> libtriton_gaudi_bridge.so beside this file
#
# The Python shim (../triton_bridge_shim.py) looks for that path, or for
# $TRITON_GAUDI_BRIDGE_HELPER if it is set.
#
# Requirements: the SynapseAI user-space headers and library, which on a Gaudi
# host come from the habanalabs packages:
#
#     /usr/include/habanalabs/synapse_api.h
#     /usr/include/habanalabs/synapse_common_types.hpp
#     /usr/include/habanalabs/tpc_kernel_lib_interface.h
#     /usr/lib/habanalabs/libSynapse.so
#
# Override any of them if the install is elsewhere:
#
#     make SYNAPSE_INCLUDE=/opt/synapse/include SYNAPSE_LIB=/opt/synapse/lib

CXX      ?= g++
CXXFLAGS ?= -O2 -fPIC -Wall -Wextra -std=c++17
SYNAPSE_INCLUDE ?= /usr/include
SYNAPSE_LIB     ?= /usr/lib/habanalabs

TARGET  := libtriton_gaudi_bridge.so
SOURCE  := triton_gaudi_bridge.cpp

.PHONY: all clean check-env

all: $(TARGET)

# Fail with a readable message rather than a wall of missing-header errors.
check-env:
	@test -f $(SYNAPSE_INCLUDE)/habanalabs/synapse_api.h || \
	  { echo "missing $(SYNAPSE_INCLUDE)/habanalabs/synapse_api.h"; \
	    echo "install the habanalabs user-space headers, or set SYNAPSE_INCLUDE"; exit 1; }
	@test -f $(SYNAPSE_LIB)/libSynapse.so || \
	  { echo "missing $(SYNAPSE_LIB)/libSynapse.so"; \
	    echo "install the habanalabs runtime, or set SYNAPSE_LIB"; exit 1; }

$(TARGET): $(SOURCE) | check-env
	$(CXX) $(CXXFLAGS) -I$(SYNAPSE_INCLUDE) -shared -o $@ $< -L$(SYNAPSE_LIB) -lSynapse

clean:
	rm -f $(TARGET)
