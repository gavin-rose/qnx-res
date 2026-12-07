# Grip Lab build.
#   make                         host build (macOS/Linux) into build/host: engine, self-test,
#                                resv-grip and resvctl with the in-process client backend
#   make test                    build and run the engine self-test on the host
#   make qnx QNX_ARCH=x86_64     cross-build with qcc (run via scripts/qnx.sh), adds resvd

QNX_ARCH ?= x86_64
CFLAGS   ?= -O2 -g
CFLAGS   += -std=c11 -Wall -Wextra -Wpedantic -Iengine/include -Isignals/include -Iruntime/include
LDLIBS   += -lm

ifeq ($(TARGET),qnx)
  CC       := qcc -Vgcc_nto$(QNX_ARCH)
  CFLAGS   += -D_QNX_SOURCE
  BUILD    := build/qnx-$(QNX_ARCH)
  CLIENT   := client_qnx
  LDLIBS   += -lsocket
else
  CFLAGS   += -D_DEFAULT_SOURCE -D_DARWIN_C_SOURCE
  BUILD    := build/host
  CLIENT   := client_local
  LDLIBS   += -lpthread
endif

BIN         := $(BUILD)/bin
LIBRESV     := $(BUILD)/libresv.a
LIBSIG      := $(BUILD)/libresv_signals.a
LIBCLIENT   := $(BUILD)/libresvc.a

CLIENT_OBJ  := $(BUILD)/runtime/$(CLIENT).o $(BUILD)/runtime/client_common.o
ifneq ($(TARGET),qnx)
  CLIENT_OBJ += $(BUILD)/runtime/instance.o
endif
RESVD_OBJ   := $(BUILD)/runtime/resvd.o $(BUILD)/runtime/http.o $(BUILD)/runtime/instance.o

HEADERS     := $(wildcard engine/include/*.h signals/include/*.h runtime/include/*.h runtime/src/*.h)

TARGETS     := $(LIBRESV) $(LIBCLIENT) $(BUILD)/test_engine $(BIN)/resv-grip $(BIN)/resvctl
ifeq ($(TARGET),qnx)
  TARGETS   += $(BIN)/resvd
endif

.PHONY: all test qnx clean
all: $(TARGETS)

$(BUILD)/engine/%.o: engine/src/%.c $(HEADERS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/signals/%.o: signals/src/%.c $(HEADERS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/runtime/%.o: runtime/src/%.c $(HEADERS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/grip/%.o: grip/%.c $(HEADERS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(LIBRESV): $(BUILD)/engine/resv.o
	$(AR) rcs $@ $^

$(LIBSIG): $(BUILD)/signals/signals.o
	$(AR) rcs $@ $^

$(LIBCLIENT): $(CLIENT_OBJ)
	$(AR) rcs $@ $^

# engine self-test (runs at boot on the target); signal generators provide its test series
$(BUILD)/test_engine: tests/test_engine.c $(LIBRESV) $(LIBSIG)
	$(CC) $(CFLAGS) $< -o $@ $(LIBRESV) $(LIBSIG) $(LDLIBS)

$(BIN)/resv-grip: $(BUILD)/grip/resv_grip.o $(LIBCLIENT) $(LIBRESV)
	@mkdir -p $(BIN)
	$(CC) $(CFLAGS) $< -o $@ $(LIBCLIENT) $(LIBRESV) $(LDLIBS)

$(BIN)/resvctl: $(BUILD)/runtime/resvctl.o $(LIBCLIENT) $(LIBRESV)
	@mkdir -p $(BIN)
	$(CC) $(CFLAGS) $< -o $@ $(LIBCLIENT) $(LIBRESV) $(LDLIBS)

$(BIN)/resvd: $(RESVD_OBJ) $(LIBRESV)
	@mkdir -p $(BIN)
	$(CC) $(CFLAGS) $(RESVD_OBJ) -o $@ $(LIBRESV) $(LDLIBS)

test: $(BUILD)/test_engine
	./$(BUILD)/test_engine

qnx:
	$(MAKE) TARGET=qnx QNX_ARCH=$(QNX_ARCH) AR=nto$(subst aarch64le,aarch64,$(QNX_ARCH))-ar all

clean:
	rm -rf build
