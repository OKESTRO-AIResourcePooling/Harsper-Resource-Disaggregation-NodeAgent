cmake_minimum_required(VERSION 3.16)
project(rdma_resource_node_agent CXX C) # C is only for cuda_compat-adjacent accelerator bits if ever added

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

option(ENABLE_MOCK_RDMA "Build in Mock RDMA Mode (plain TCP + memcpy, no RDMA hardware/libibverbs/librdmacm required)" OFF)

add_compile_options(-Wall -Wextra)
find_package(Threads REQUIRED)

if(ENABLE_MOCK_RDMA)
    add_compile_definitions(ENABLE_MOCK_RDMA)
    message(STATUS "Mock RDMA Mode ENABLED (no RDMA hardware required)")
else()
    find_path(IBVERBS_INCLUDE_DIR NAMES infiniband/verbs.h)
    find_library(IBVERBS_LIBRARY NAMES ibverbs)
    find_path(RDMACM_INCLUDE_DIR NAMES rdma/rdma_cma.h)
    find_library(RDMACM_LIBRARY NAMES rdmacm)
    if(NOT IBVERBS_LIBRARY OR NOT RDMACM_LIBRARY)
        message(FATAL_ERROR
            "libibverbs/librdmacm not found. Configure with -DENABLE_MOCK_RDMA=ON to build "
            "without RDMA hardware.")
    endif()
    message(STATUS "Real RDMA Mode ENABLED (libibverbs + librdmacm)")
endif()

find_package(Protobuf REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(GRPCPP REQUIRED grpc++)

find_program(GRPC_CPP_PLUGIN_EXECUTABLE grpc_cpp_plugin)
if(NOT GRPC_CPP_PLUGIN_EXECUTABLE)
    message(FATAL_ERROR "grpc_cpp_plugin not found. Install protobuf-compiler-grpc.")
endif()
if(NOT Protobuf_PROTOC_EXECUTABLE)
    message(FATAL_ERROR "protoc not found. Install protobuf-compiler.")
endif()

set(PROTO_DIR ${CMAKE_SOURCE_DIR}/proto)
set(PROTO_FILE ${PROTO_DIR}/resource_control.proto)
set(PROTO_GEN_DIR ${CMAKE_BINARY_DIR}/generated)
file(MAKE_DIRECTORY ${PROTO_GEN_DIR})

set(PROTO_SRCS ${PROTO_GEN_DIR}/resource_control.pb.cc)
set(PROTO_HDRS ${PROTO_GEN_DIR}/resource_control.pb.h)
set(GRPC_SRCS  ${PROTO_GEN_DIR}/resource_control.grpc.pb.cc)
set(GRPC_HDRS  ${PROTO_GEN_DIR}/resource_control.grpc.pb.h)

add_custom_command(
    OUTPUT ${PROTO_SRCS} ${PROTO_HDRS} ${GRPC_SRCS} ${GRPC_HDRS}
    COMMAND ${Protobuf_PROTOC_EXECUTABLE}
    ARGS --cpp_out=${PROTO_GEN_DIR} --grpc_out=${PROTO_GEN_DIR}
         --plugin=protoc-gen-grpc=${GRPC_CPP_PLUGIN_EXECUTABLE}
         -I ${PROTO_DIR} ${PROTO_FILE}
    DEPENDS ${PROTO_FILE}
    COMMENT "Generating gRPC/Protobuf sources from resource_control.proto"
    VERBATIM
)
add_custom_target(generate_resource_proto DEPENDS ${PROTO_SRCS} ${PROTO_HDRS} ${GRPC_SRCS} ${GRPC_HDRS})

set(ACCEL_PROTO_FILE ${PROTO_DIR}/accelerator_control.proto)
set(ACCEL_PROTO_SRCS ${PROTO_GEN_DIR}/accelerator_control.pb.cc)
set(ACCEL_PROTO_HDRS ${PROTO_GEN_DIR}/accelerator_control.pb.h)
set(ACCEL_GRPC_SRCS  ${PROTO_GEN_DIR}/accelerator_control.grpc.pb.cc)
set(ACCEL_GRPC_HDRS  ${PROTO_GEN_DIR}/accelerator_control.grpc.pb.h)

add_custom_command(
    OUTPUT ${ACCEL_PROTO_SRCS} ${ACCEL_PROTO_HDRS} ${ACCEL_GRPC_SRCS} ${ACCEL_GRPC_HDRS}
    COMMAND ${Protobuf_PROTOC_EXECUTABLE}
    ARGS --cpp_out=${PROTO_GEN_DIR} --grpc_out=${PROTO_GEN_DIR}
         --plugin=protoc-gen-grpc=${GRPC_CPP_PLUGIN_EXECUTABLE}
         -I ${PROTO_DIR} ${ACCEL_PROTO_FILE}
    DEPENDS ${ACCEL_PROTO_FILE} ${PROTO_FILE}
    COMMENT "Generating gRPC/Protobuf sources from accelerator_control.proto"
    VERBATIM
)
add_custom_target(generate_accelerator_proto DEPENDS ${ACCEL_PROTO_SRCS} ${ACCEL_PROTO_HDRS} ${ACCEL_GRPC_SRCS} ${ACCEL_GRPC_HDRS})

add_library(resource_proto STATIC ${PROTO_SRCS} ${PROTO_HDRS} ${GRPC_SRCS} ${GRPC_HDRS}
            ${ACCEL_PROTO_SRCS} ${ACCEL_PROTO_HDRS} ${ACCEL_GRPC_SRCS} ${ACCEL_GRPC_HDRS})
add_dependencies(resource_proto generate_resource_proto generate_accelerator_proto)
target_include_directories(resource_proto PUBLIC ${PROTO_GEN_DIR} ${Protobuf_INCLUDE_DIRS} ${GRPCPP_INCLUDE_DIRS})
target_link_directories(resource_proto PUBLIC ${GRPCPP_LIBRARY_DIRS})
target_link_libraries(resource_proto PUBLIC ${Protobuf_LIBRARIES} ${GRPCPP_LIBRARIES})
target_compile_options(resource_proto PUBLIC ${GRPCPP_CFLAGS_OTHER})

include_directories(
    ${CMAKE_SOURCE_DIR}/common/include
    ${CMAKE_SOURCE_DIR}/middleware/include
    ${CMAKE_SOURCE_DIR}/driver_interface/include
    ${CMAKE_SOURCE_DIR}/firmware_interface/include
    ${CMAKE_SOURCE_DIR}/grpc_control/include
    ${CMAKE_SOURCE_DIR}/node_agent/include
)

file(GLOB COMMON_SRC ${CMAKE_SOURCE_DIR}/common/src/*.cpp)
add_library(common_lib STATIC ${COMMON_SRC})
target_link_libraries(common_lib PUBLIC Threads::Threads)

file(GLOB MIDDLEWARE_SRC ${CMAKE_SOURCE_DIR}/middleware/src/*.cpp)
add_library(middleware_lib STATIC ${MIDDLEWARE_SRC})
target_link_libraries(middleware_lib PUBLIC common_lib)
if(NOT ENABLE_MOCK_RDMA)
    target_include_directories(middleware_lib PUBLIC ${IBVERBS_INCLUDE_DIR} ${RDMACM_INCLUDE_DIR})
    target_link_libraries(middleware_lib PUBLIC ${IBVERBS_LIBRARY} ${RDMACM_LIBRARY})
endif()

file(GLOB FIRMWARE_SRC ${CMAKE_SOURCE_DIR}/firmware_interface/src/*.cpp)
add_library(firmware_lib STATIC ${FIRMWARE_SRC})
target_link_libraries(firmware_lib PUBLIC common_lib)

file(GLOB DRIVER_SRC ${CMAKE_SOURCE_DIR}/driver_interface/src/*.cpp)
add_library(driver_lib STATIC ${DRIVER_SRC})
target_link_libraries(driver_lib PUBLIC common_lib firmware_lib)

add_library(accelerator_runtime_lib STATIC
    ${CMAKE_SOURCE_DIR}/accelerator_runtime/src/remote_tensor.cpp
    ${CMAKE_SOURCE_DIR}/accelerator_runtime/src/mock_cuda_backend.cpp
    ${CMAKE_SOURCE_DIR}/accelerator_runtime/src/real_cuda_backend.cpp
    ${CMAKE_SOURCE_DIR}/accelerator_runtime/src/accelerator_session_manager.cpp
)
target_include_directories(accelerator_runtime_lib PUBLIC ${CMAKE_SOURCE_DIR}/accelerator_runtime/include)
target_link_libraries(accelerator_runtime_lib PUBLIC common_lib middleware_lib resource_proto ${CMAKE_DL_LIBS})

# grpc_control: only the Node-side half of the full monorepo's grpc_control --
# grpc_node_server.cpp (NodeControlService + AcceleratorControlService, needs
# node_agent.h) and grpc_host_client.cpp (Node's outbound register/heartbeat
# calls to the Host's HostControlService). The Host-side half
# (grpc_host_server.cpp/grpc_node_client.cpp) lives in the HostAgent repo
# instead -- grpc_host_server.cpp needs host_agent.h, which does not exist here.
add_library(grpc_control STATIC
    ${CMAKE_SOURCE_DIR}/grpc_control/src/grpc_node_server.cpp
    ${CMAKE_SOURCE_DIR}/grpc_control/src/grpc_host_client.cpp
    ${CMAKE_SOURCE_DIR}/grpc_control/src/peer_identity.cpp
    ${CMAKE_SOURCE_DIR}/grpc_control/src/tls_util.cpp
)
target_link_libraries(grpc_control PUBLIC resource_proto common_lib accelerator_runtime_lib)
target_include_directories(grpc_control PUBLIC ${CMAKE_SOURCE_DIR}/node_agent/include)

file(GLOB NODE_AGENT_SRC ${CMAKE_SOURCE_DIR}/node_agent/src/*.cpp)
list(REMOVE_ITEM NODE_AGENT_SRC ${CMAKE_SOURCE_DIR}/node_agent/src/main.cpp)
add_library(node_agent_lib STATIC ${NODE_AGENT_SRC})
target_link_libraries(node_agent_lib PUBLIC common_lib middleware_lib driver_lib firmware_lib grpc_control resource_proto accelerator_runtime_lib)

add_executable(node_agent ${CMAKE_SOURCE_DIR}/node_agent/src/main.cpp)
target_link_libraries(node_agent PRIVATE node_agent_lib common_lib middleware_lib driver_lib firmware_lib grpc_control resource_proto node_agent_lib)

# --------------------------------------------------------------------------
# Bundled CLI clients (app/) -- kept alongside Node Agent so this repo is a
# complete, independently buildable unit (per project decision: client code
# is duplicated into both the HostAgent and NodeAgent repos).
# --------------------------------------------------------------------------
add_executable(resource_client ${CMAKE_SOURCE_DIR}/app/resource_client.cpp)
target_link_libraries(resource_client PRIVATE common_lib middleware_lib resource_proto grpc_control)

add_executable(rdma_test_client ${CMAKE_SOURCE_DIR}/app/rdma_test_client.cpp)
target_link_libraries(rdma_test_client PRIVATE common_lib middleware_lib)

add_executable(accel_test_client ${CMAKE_SOURCE_DIR}/app/accel_test_client.cpp)
target_link_libraries(accel_test_client PRIVATE common_lib middleware_lib resource_proto grpc_control)

add_executable(cat_dog_rdma_client ${CMAKE_SOURCE_DIR}/app/cat_dog_rdma_client.cpp)
target_link_libraries(cat_dog_rdma_client PRIVATE common_lib middleware_lib resource_proto grpc_control)

add_executable(object_detect_rdma_client ${CMAKE_SOURCE_DIR}/app/object_detect_rdma_client.cpp)
target_link_libraries(object_detect_rdma_client PRIVATE common_lib middleware_lib resource_proto grpc_control)

add_executable(e2e_bandwidth_client ${CMAKE_SOURCE_DIR}/app/e2e_bandwidth_client.cpp)
target_link_libraries(e2e_bandwidth_client PRIVATE common_lib middleware_lib resource_proto grpc_control)

add_executable(cmd_rtt_client ${CMAKE_SOURCE_DIR}/app/cmd_rtt_client.cpp)
target_link_libraries(cmd_rtt_client PRIVATE common_lib middleware_lib resource_proto grpc_control)

# --------------------------------------------------------------------------
# C++ Public SDK (clients/cpp/rdma_resource) -- thin wrapper over the gRPC
# stubs used by the CLI clients above.
# --------------------------------------------------------------------------
add_library(rdma_resource_sdk STATIC
    ${CMAKE_SOURCE_DIR}/clients/cpp/rdma_resource/src/client.cpp)
target_include_directories(rdma_resource_sdk PUBLIC
    ${CMAKE_SOURCE_DIR}/clients/cpp/rdma_resource/include)
target_link_libraries(rdma_resource_sdk PUBLIC common_lib middleware_lib resource_proto grpc_control)

add_executable(sdk_smoke_test ${CMAKE_SOURCE_DIR}/clients/cpp/rdma_resource/examples/sdk_smoke_test.cpp)
target_link_libraries(sdk_smoke_test PRIVATE rdma_resource_sdk)

message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "Targets: node_agent, resource_client, cmd_rtt_client, and other app/ CLI clients")
