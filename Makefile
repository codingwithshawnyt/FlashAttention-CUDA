NVCC = nvcc
NVCC_FLAGS = -O3 -std=c++17 -arch=sm_75 --use_fast_math -Iinclude

SRCS = src/main.cu src/flash_attention.cu
OBJS = $(SRCS:.cu=.o)
TARGET = flash_attention

all: $(TARGET)

$(TARGET): $(OBJS)
	$(NVCC) $(NVCC_FLAGS) -o $@ $^

%.o: %.cu
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

clean:
	rm -f $(OBJS) $(TARGET)

.PHONY: all clean
