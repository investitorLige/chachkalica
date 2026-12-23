# Builds libnvdsgst_chachka.so (GStreamer elements chachkaregions + chachkamerge)
# against the DeepStream 9.1 headers:
#   make                      # inside nvcr.io/nvidia/deepstream:9.1-triton-multiarch
#   make OUT=/some/dir/libnvdsgst_chachka.so
DS_ROOT ?= /opt/nvidia/deepstream/deepstream
CUDA_INC ?= /usr/local/cuda/include
OUT ?= libnvdsgst_chachka.so
SRCS := gstchachka.cpp

GST_CFLAGS ?= $(shell pkg-config --cflags gstreamer-1.0 gstreamer-base-1.0)
GST_LIBS ?= $(shell pkg-config --libs gstreamer-1.0 gstreamer-base-1.0)
CXXFLAGS := -O2 -Wall -fPIC -std=c++17 -I$(DS_ROOT)/sources/includes -I$(CUDA_INC) $(GST_CFLAGS)
LDFLAGS := -shared -Wl,--no-undefined -L$(DS_ROOT)/lib -lnvdsgst_meta -lnvds_meta \
           -lnvbufsurface -Wl,-rpath,$(DS_ROOT)/lib $(GST_LIBS)

$(OUT): $(SRCS) chachka_regions.hpp
	$(CXX) $(CXXFLAGS) -o $@ $(SRCS) $(LDFLAGS)

clean:
	rm -f $(OUT)

.PHONY: clean
