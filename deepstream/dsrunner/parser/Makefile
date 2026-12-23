# Builds libnvds_chachka.so against the DeepStream 9.1 headers: the bbox parser
# (nvdsparsebbox_chachka.cpp) and the letterbox custom processor
# (nvdsinferserver_chachka_process.cpp). nvinferserver takes one custom_lib, so
# both live in the same library.
#   make                      # inside nvcr.io/nvidia/deepstream:9.1-triton-multiarch
#   make OUT=/some/dir/libnvds_chachka.so
DS_ROOT ?= /opt/nvidia/deepstream/deepstream
CUDA_INC ?= /usr/local/cuda/include
OUT ?= libnvds_chachka.so
SRCS := nvdsparsebbox_chachka.cpp nvdsinferserver_chachka_process.cpp

# glib: nvdsmeta.h (the processor reads object rects as a second stage).
GLIB_CFLAGS ?= $(shell pkg-config --cflags glib-2.0 2>/dev/null || echo -I/usr/include/glib-2.0 -I/usr/lib/$(shell uname -m)-linux-gnu/glib-2.0/include)
CXXFLAGS := -O2 -Wall -fPIC -std=c++17 -I$(DS_ROOT)/sources/includes \
            -I$(DS_ROOT)/sources/includes/nvdsinferserver -I$(CUDA_INC) $(GLIB_CFLAGS)
LDFLAGS := -shared -Wl,--no-undefined -L$(DS_ROOT)/lib -lnvinfer_plugin -lnvds_infer

$(OUT): $(SRCS)
	$(CXX) $(CXXFLAGS) -o $@ $(SRCS) $(LDFLAGS)

clean:
	rm -f $(OUT)

.PHONY: clean
