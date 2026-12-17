#include "compute.h"
#ifdef _WIN32
#include <windows.h>
#include <pdh.h>
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_TIMESTAMPS 8192
#define EXTRA_COMMANDS 31  /* modes 2..32: general prompt tails use 25-30 */

typedef struct { uint64_t device; uint32_t bytes, host; } TransferSpan;

/* One host-visible storage arena. The caller owns offsets (in 32-bit words)
 * and records its dispatch sequence once, then updates inputs and replays it. */
struct Compute {
    int owns_device, profile_mode, recording_mode, wave32;
    uint32_t wmma_gfx12; /* 1 on RDNA4: cooperative matrices use the gfx12 lane layout */
    VkInstance instance;
    VkDevice device;
    VkQueue queue;
    VkPhysicalDevice gpu;
    uint32_t bytes, mapped_bytes, family;
    VkBuffer local_buffer, workspace;
    VkDeviceMemory workspace_memory;
    uint32_t workspace_bytes;
    int owns_workspace, borrows_local, place, local_in_host, sparse;
    VkDeviceMemory host_memory;      /* system-RAM pages of a split (sparse) arena */
    /* Where each page of a split arena is bound now (0 VRAM, 1 system RAM) and at which offset of that memory,
       so that pages can trade places (citron_exchange_ranges). */
    uint8_t *page_host; uint64_t *page_memory_offset; uint64_t page_size, page_count;
    VkBuffer exchange_buffer; VkDeviceMemory exchange_memory;
    Compute *exchange_root; uint32_t exchange_bytes;
    uint64_t *split_ranges, host_bytes; /* byte ranges asked to live in system RAM; bytes that did */
    uint32_t split_count;
    VkBuffer kv_buffer;
    VkDeviceMemory kv_memory;
    void *kv_mapped;
    uint32_t kv_bytes;
    int kv_separate;
    // Prefill copy of one group's host K/V cache in VRAM, shared by all groups.
    VkBuffer kv_stage;
    VkDeviceMemory kv_stage_memory;
    uint32_t kv_stage_bytes;
    int owns_stage;
    uint32_t private_mask, shared_mask;
    VkDeviceMemory local_memory;
    VkBuffer buffer;
    VkDeviceMemory memory;
    void *mapped;
    TransferSpan *spans;
    uint32_t span_count, host_table_bytes, host_table_offset, bindings;
    int invalid_transfer;
    VkDescriptorSetLayout set_layout;
    VkPipelineLayout layout;
    VkPipeline pipelines[256];
    uint32_t pipeline_count;
    VkDescriptorPool descriptors;
    VkDescriptorSet set;
    VkCommandPool commands;
    VkCommandBuffer cmd, decode_cmd, prompt_cmd, extra[EXTRA_COMMANDS];
    VkQueryPool timers;
    float timestamp_ns;
    uint32_t timed_dispatches;
    char name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
};

void citron_free(Compute *c) {
    if (!c) return;
    if (c->device) {
        vkDeviceWaitIdle(c->device);
        // A sparse exchange buffer belongs to this device; release it before the device.
        if (c->exchange_buffer) {
            vkDestroyBuffer(c->device, c->exchange_buffer, NULL);
            vkFreeMemory(c->device, c->exchange_memory, NULL);
        }
        vkDestroyQueryPool(c->device, c->timers, NULL);
        vkDestroyCommandPool(c->device, c->commands, NULL);
        vkDestroyDescriptorPool(c->device, c->descriptors, NULL);
        for (uint32_t i = 0; i < c->pipeline_count; ++i)
            vkDestroyPipeline(c->device, c->pipelines[i], NULL);
        vkDestroyPipelineLayout(c->device, c->layout, NULL);
        vkDestroyDescriptorSetLayout(c->device, c->set_layout, NULL);
        if (c->mapped) vkUnmapMemory(c->device, c->memory);
        if (c->owns_workspace) {
            vkDestroyBuffer(c->device, c->workspace, NULL);
            vkFreeMemory(c->device, c->workspace_memory, NULL);
        }
        if (!c->borrows_local) vkDestroyBuffer(c->device, c->local_buffer, NULL);
        vkFreeMemory(c->device, c->local_memory, NULL);
        vkFreeMemory(c->device, c->host_memory, NULL);
        vkDestroyBuffer(c->device, c->buffer, NULL);
        vkFreeMemory(c->device, c->memory, NULL);
        vkDestroyBuffer(c->device, c->kv_buffer, NULL);
        vkFreeMemory(c->device, c->kv_memory, NULL);
        if (c->owns_stage) {
            vkDestroyBuffer(c->device, c->kv_stage, NULL);
            vkFreeMemory(c->device, c->kv_stage_memory, NULL);
        }
        if (c->owns_device) vkDestroyDevice(c->device, NULL);
    }
    if (c->owns_device && c->instance) vkDestroyInstance(c->instance, NULL);
    free(c->spans);
    free(c->split_ranges);
    free(c->page_host);
    free(c->page_memory_offset);
    free(c);
}

void citron_workspace_masks(Compute *c, uint32_t private_mask, uint32_t shared_mask) {
    c->private_mask = private_mask;
    c->shared_mask = shared_mask;
}

static int add_pipeline(Compute *c, const uint32_t *code, size_t length, uint32_t count, const uint32_t *values, int wave32) {
    if (c->pipeline_count == sizeof(c->pipelines)/sizeof(c->pipelines[0]) || count > 2) return VK_ERROR_TOO_MANY_OBJECTS;
    VkSpecializationMapEntry entries[5] = {{0,0,4},{1,4,4}};
    uint32_t data[5] = {0};
    if (count) memcpy(data, values, count*sizeof(*data));
    if (c->workspace_bytes) {
        entries[count] = (VkSpecializationMapEntry){2, count*4, 4};
        data[count++] = c->private_mask;
        entries[count] = (VkSpecializationMapEntry){3, count*4, 4};
        data[count++] = c->shared_mask;
    }
    /* Constant 7 selects the gfx12 fragment layout (shaders/wmma_layout.glsl). */
    entries[count] = (VkSpecializationMapEntry){7, count*4, 4};
    data[count++] = c->wmma_gfx12;
    VkSpecializationInfo spec = {count, entries, count*4, data};
    VkShaderModuleCreateInfo sm = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = length, .pCode = code};
    VkShaderModule shader;
    VkResult rc = vkCreateShaderModule(c->device, &sm, NULL, &shader);
    if (rc != VK_SUCCESS) return rc;
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo wave = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
        .requiredSubgroupSize = 32};
    VkComputePipelineCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .layout = c->layout, .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .pNext = wave32 && c->wave32 ? &wave : NULL, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = shader, .pName = "main", .pSpecializationInfo = &spec}};
    rc = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &pi, NULL, &c->pipelines[c->pipeline_count]);
    vkDestroyShaderModule(c->device, shader, NULL);
    if (rc == VK_SUCCESS) ++c->pipeline_count;
    return rc;
}

int citron_add_variant(Compute *c, const uint32_t *code, size_t length, uint32_t count, const uint32_t *values) {
    return add_pipeline(c, code, length, count, values, 0);
}

int citron_add_wave32_variant(Compute *c, const uint32_t *code, size_t length, uint32_t count, const uint32_t *values) {
    return add_pipeline(c, code, length, count, values, 1);
}

int citron_add_matrix_kernel(Compute *c, const uint32_t *code, size_t length, int single_wave) {
    uint32_t size = c->wave32 ? 32 : 64;
    return add_pipeline(c, code, length, single_wave ? 1 : 0, &size, 1);
}

int citron_add_kernel(Compute *c, const uint32_t *code, size_t length) {
    return citron_add_variant(c, code, length, 0, NULL);
}

#define CHECK(call) do { rc = (call); if (rc != VK_SUCCESS) goto fail; } while (0)
static VkResult create_mapped_buffer(Compute *c,uint32_t bytes,int transfer) {
    VkResult rc;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
    CHECK(vkCreateBuffer(c->device, &bi, NULL, &c->buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c->device, c->buffer, &req);
    VkPhysicalDeviceMemoryProperties mem;
    vkGetPhysicalDeviceMemoryProperties(c->gpu, &mem);
    VkMemoryPropertyFlags flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t i=mem.memoryTypeCount;
    int best=-1;
    for (uint32_t j=0;j<mem.memoryTypeCount;j++) {
        VkMemoryPropertyFlags properties=mem.memoryTypes[j].propertyFlags;
        if (!(req.memoryTypeBits & (1u<<j)) || (properties & flags)!=flags) continue;
        int local=(properties & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)!=0;
        int cached=(properties & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)!=0;
        // Readback spans carry tens of KiB of features per accepted token back to the CPU.
        // The first, arena-sized buffer only stages the weights for citron_upload and is
        // compacted away right after it. Keep it in system memory: in the host-visible VRAM
        // window (ReBAR/SAM) it doubled the VRAM of every group while it uploaded, and on
        // Windows, where the driver does not move it out, the last group failed with
        // VK_ERROR_OUT_OF_DEVICE_MEMORY. CITRON_STAGING=vram restores the old choice.
        static int staging_vram = -1;
        if (staging_vram < 0) { const char *e = getenv("CITRON_STAGING"); staging_vram = e && !strcmp(e, "vram"); }
        // Match upstream's host-cached staging and readback preference by default.
        int score=2*cached + !local;
        if (!transfer && staging_vram) score=local;
#ifdef _WIN32
        // Do not let a cached ReBAR heap outrank system RAM for the full initial arena.
        if (!transfer && !staging_vram) score=2*!local + cached;
#endif
        if (score>best) { i=j; best=score; }
    }
    if (i == mem.memoryTypeCount) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
    VkMemoryAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size, .memoryTypeIndex = i};
    CHECK(vkAllocateMemory(c->device, &alloc, NULL, &c->memory));
    CHECK(vkBindBufferMemory(c->device, c->buffer, c->memory, 0));
    c->mapped_bytes = bytes;
    CHECK(vkMapMemory(c->device, c->memory, 0, bytes, 0, &c->mapped));
    return VK_SUCCESS;
fail:
    return rc;
}

/* Cooperative-matrix generation of a Radeon: 11 (RDNA3), 12 (RDNA4) or 0.
 * RADV names carry the gfx target ("RADV GFX1201"); other drivers only the
 * model. CITRON_WMMA=gfx11|gfx12 overrides the guess. */
static int radeon_generation(const VkPhysicalDeviceProperties *props) {
    const char *force = getenv("CITRON_WMMA");
    if (force && !strcmp(force, "gfx11")) return 11;
    if (force && !strcmp(force, "gfx12")) return 12;
    if (props->vendorID != 0x1002) return 0;
    const char *name = props->deviceName;
    if (strstr(name, "GFX12")) return 12;
    if (strstr(name, "GFX11")) return 11;
    static const char *const rdna4[] = {"RX 9070", "RX 9060", "AI PRO R9700", "AI PRO R9600"};
    static const char *const rdna3[] = {"RX 7900", "RX 7800", "RX 7700", "RX 7650", "RX 7600", "PRO W7"};
    for (size_t i = 0; i < sizeof(rdna4)/sizeof(*rdna4); ++i) if (strstr(name, rdna4[i])) return 12;
    for (size_t i = 0; i < sizeof(rdna3)/sizeof(*rdna3); ++i) if (strstr(name, rdna3[i])) return 11;
    return 0;
}

/* The first RDNA3 or RDNA4 Radeon, or the one at index. */
static VkResult select_gpu(VkInstance instance, int index, VkPhysicalDevice *gpu,
                           VkPhysicalDeviceProperties *props, char *error) {
    VkResult rc;
    do {
        uint32_t count = 0;
        rc = vkEnumeratePhysicalDevices(instance, &count, NULL);
        if (rc != VK_SUCCESS) return rc;
        if (!count) break;
        VkPhysicalDevice *devices = calloc(count, sizeof(*devices));
        if (!devices) return VK_ERROR_OUT_OF_HOST_MEMORY;
        rc = vkEnumeratePhysicalDevices(instance, &count, devices);
        if (rc == VK_SUCCESS) {
            for (uint32_t i = 0; i < count; ++i) {
                if (index >= 0 && i != (uint32_t)index) continue;
                vkGetPhysicalDeviceProperties(devices[i], props);
                if (radeon_generation(props)) {
                    *gpu = devices[i];
                    free(devices);
                    return VK_SUCCESS;
                }
                if (index >= 0) {
                    snprintf(error, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 128,
                             "Vulkan GPU %d is %s. Citron requires an RDNA3 or RDNA4 Radeon (set CITRON_WMMA=gfx11 or gfx12 to override).", index, props->deviceName);
                }
            }
        }
        free(devices);
    } while (rc == VK_INCOMPLETE);
    if (rc != VK_SUCCESS) return rc;
    if (!error[0]) {
        if (index >= 0)
            snprintf(error, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 128, "Vulkan GPU index %d was not found", index);
        else
            strcpy(error, "No RDNA3 or RDNA4 Radeon is visible to Vulkan");
    }
    return VK_ERROR_INITIALIZATION_FAILED;
}

int citron_create(Compute **out, uint32_t bytes, const uint32_t *code, size_t length, Compute *parent, int gpu_index, char device_error[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 128], int profile_decode, uint32_t host_table_bytes, uint32_t shared_buffers, uint32_t workspace_bytes, int host_staging) {
    device_error[0] = 0;
    Compute *c = calloc(1, sizeof(*c));
    if (!c) return VK_ERROR_OUT_OF_HOST_MEMORY;
    VkResult rc;
    VkPhysicalDevice gpu;
    uint32_t family = 0;
    int timestamps = 0;
    VkPhysicalDeviceProperties props;
    c->bytes = bytes;
    c->workspace_bytes = workspace_bytes;
    c->host_table_bytes = host_table_bytes;
    const char *exchange = getenv("CITRON_EXCHANGE_MIB");
    unsigned shared = exchange && !strcmp(exchange,"8") ? 8 :
                      exchange && !strcmp(exchange,"16") ? 16 :
                      exchange && !strcmp(exchange,"32") ? 32 : 0;
    c->exchange_root = shared && parent ? parent->exchange_root : c;
    c->exchange_bytes = (shared ? shared : 4u) << 20;
    if (parent) {
        c->gpu = gpu = parent->gpu;
        c->device = parent->device;
        c->wave32 = parent->wave32;
        c->wmma_gfx12 = parent->wmma_gfx12;
        c->sparse = parent->sparse;
        c->queue = parent->queue;
        family = parent->family;
        timestamps = parent->timestamp_ns > 0;
        vkGetPhysicalDeviceProperties(gpu, &props);
        memcpy(c->name, parent->name, sizeof(c->name));
    } else {
        c->owns_device = 1;
        VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3};
        VkInstanceCreateInfo instance = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
        CHECK(vkCreateInstance(&instance, NULL, &c->instance));
        CHECK(select_gpu(c->instance, gpu_index, &gpu, &props, device_error));
        c->gpu = gpu;
        c->wmma_gfx12 = radeon_generation(&props) == 12;
        uint32_t n = 0;
        memcpy(c->name, props.deviceName, sizeof(c->name));
        if (bytes > props.limits.maxStorageBufferRange) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, NULL);
        VkQueueFamilyProperties *families = calloc(n, sizeof(*families));
        if (!families) { rc = VK_ERROR_OUT_OF_HOST_MEMORY; goto fail; }
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, families);
        while (family < n && !(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++family;
        timestamps = family < n && families[family].timestampValidBits == 64;
        int sparse_queue = family < n && (families[family].queueFlags & VK_QUEUE_SPARSE_BINDING_BIT);
        free(families);
        if (family == n) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
        float priority = 1;
        VkDeviceQueueCreateInfo qi = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = &priority};
        VkPhysicalDeviceVulkan13Features v13 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceFeatures2 features = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &v13};
        vkGetPhysicalDeviceFeatures2(gpu, &features);
        if (!v13.shaderIntegerDotProduct) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
        /* Sparse binding lets one arena keep its rarely used expert pages in system RAM. */
        const char *no_sparse = getenv("CITRON_SPARSE");
        c->sparse = sparse_queue && features.features.sparseBinding && !(no_sparse && no_sparse[0] == '0');
        VkPhysicalDeviceFeatures enabled = {.sparseBinding = c->sparse ? VK_TRUE : VK_FALSE};
        VkPhysicalDeviceSubgroupSizeControlProperties subgroup = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
        VkPhysicalDeviceProperties2 props2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &subgroup};
        vkGetPhysicalDeviceProperties2(gpu, &props2);
        c->wave32 = v13.subgroupSizeControl && subgroup.minSubgroupSize <= 32 && subgroup.maxSubgroupSize >= 32 &&
                    (subgroup.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT);
        v13 = (VkPhysicalDeviceVulkan13Features){.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
            .shaderIntegerDotProduct = VK_TRUE, .subgroupSizeControl = c->wave32};
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR matrix = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        VkPhysicalDeviceVulkan12Features v12 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &matrix};
        VkPhysicalDeviceVulkan11Features v11 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &v12};
        features.pNext = &v11;
        vkGetPhysicalDeviceFeatures2(gpu, &features);
        if (workspace_bytes && !v12.shaderStorageBufferArrayNonUniformIndexing) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
        int cooperative = matrix.cooperativeMatrix && v12.shaderFloat16 && v11.storageBuffer16BitAccess;
        matrix.cooperativeMatrixRobustBufferAccess = VK_FALSE;
        v12 = (VkPhysicalDeviceVulkan12Features){.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
            .shaderFloat16 = cooperative, .shaderInt8 = v12.shaderInt8,
            .shaderStorageBufferArrayNonUniformIndexing = workspace_bytes != 0,
            .vulkanMemoryModel = v12.vulkanMemoryModel, .pNext = &matrix};
        v11 = (VkPhysicalDeviceVulkan11Features){.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
            .storageBuffer16BitAccess = cooperative, .pNext = &v12};
        if (!cooperative) v12.pNext = NULL;
        v13.pNext = &v11;
        const char *extensions[] = {VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME};
        VkDeviceCreateInfo di = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            .queueCreateInfoCount = 1, .pQueueCreateInfos = &qi, .pNext = &v13,
            .enabledExtensionCount = cooperative ? 1u : 0u, .ppEnabledExtensionNames = extensions,
            .pEnabledFeatures = &enabled};
        CHECK(vkCreateDevice(gpu, &di, NULL, &c->device));
        vkGetDeviceQueue(c->device, family, 0, &c->queue);
    }
    c->family = family;
    if (bytes > props.limits.maxStorageBufferRange) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
    // An arena that citron_upload copies to device memory is staged in
    // system memory, so loading it does not hold a second copy in VRAM.
    CHECK(create_mapped_buffer(c,bytes,host_staging));
    if (shared_buffers>6) { rc=VK_ERROR_INITIALIZATION_FAILED; goto fail; }
    uint32_t bindings = c->bindings = (host_table_bytes ? 2 : 1) + shared_buffers;
    VkDescriptorSetLayoutBinding binding[10];
    for (uint32_t i=0; i<bindings; ++i)
        binding[i] = (VkDescriptorSetLayoutBinding){.binding=i, .descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount=1, .stageFlags=VK_SHADER_STAGE_COMPUTE_BIT};
    if (workspace_bytes) binding[0].descriptorCount = 2;
    // Binding 8: the K/V cache, the arena itself unless citron_kv_buffer
    // places it in system memory.
    // Binding 9: the K/V cache as prefill attention reads it, the arena
    // itself or the shared VRAM copy of a host cache.
    for (uint32_t i=0; i<2; ++i)
        binding[bindings+i] = (VkDescriptorSetLayoutBinding){.binding=8+i, .descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount=1, .stageFlags=VK_SHADER_STAGE_COMPUTE_BIT};
    VkDescriptorSetLayoutCreateInfo sl = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = bindings+2, .pBindings = binding};
    CHECK(vkCreateDescriptorSetLayout(c->device, &sl, NULL, &c->set_layout));
    VkPushConstantRange push = {.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = 64};
    VkPipelineLayoutCreateInfo pl = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &c->set_layout, .pushConstantRangeCount = 1, .pPushConstantRanges = &push};
    CHECK(vkCreatePipelineLayout(c->device, &pl, NULL, &c->layout));
    CHECK(citron_add_kernel(c, code, length));
    VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, bindings + 2 + (workspace_bytes != 0)};
    VkDescriptorPoolCreateInfo dp = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &ps};
    CHECK(vkCreateDescriptorPool(c->device, &dp, NULL, &c->descriptors));
    VkDescriptorSetAllocateInfo sa = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = c->descriptors, .descriptorSetCount = 1, .pSetLayouts = &c->set_layout};
    CHECK(vkAllocateDescriptorSets(c->device, &sa, &c->set));
    VkDescriptorBufferInfo db = {c->buffer, 0, bytes};
    VkWriteDescriptorSet write = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = c->set, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &db};
    vkUpdateDescriptorSets(c->device, 1, &write, 0, NULL);
    write.dstBinding = 8;
    vkUpdateDescriptorSets(c->device, 1, &write, 0, NULL);
    write.dstBinding = 9;
    vkUpdateDescriptorSets(c->device, 1, &write, 0, NULL);
    write.dstBinding = 0;
    if (parent && parent->kv_stage) {
        c->kv_stage = parent->kv_stage;
        c->kv_stage_bytes = parent->kv_stage_bytes;
    }
    if (workspace_bytes) {
        if (parent) {
            if (parent->workspace_bytes != workspace_bytes) { rc = VK_ERROR_INITIALIZATION_FAILED; goto fail; }
            c->workspace = parent->workspace;
        } else {
            c->owns_workspace = 1;
            VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = workspace_bytes,
                .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
            CHECK(vkCreateBuffer(c->device, &bi, NULL, &c->workspace));
            VkMemoryRequirements req;
            VkPhysicalDeviceMemoryProperties mem;
            vkGetBufferMemoryRequirements(c->device, c->workspace, &req);
            vkGetPhysicalDeviceMemoryProperties(c->gpu, &mem);
            uint32_t i = 0;
            while (i < mem.memoryTypeCount && (!(req.memoryTypeBits & (1u << i)) ||
                   !(mem.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))) ++i;
            if (i == mem.memoryTypeCount) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
            VkMemoryAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size, .memoryTypeIndex = i};
            CHECK(vkAllocateMemory(c->device, &alloc, NULL, &c->workspace_memory));
            CHECK(vkBindBufferMemory(c->device, c->workspace, c->workspace_memory, 0));
        }
        db = (VkDescriptorBufferInfo){c->workspace, 0, workspace_bytes};
        write.dstArrayElement = 1;
        vkUpdateDescriptorSets(c->device, 1, &write, 0, NULL);
    }
    VkCommandPoolCreateInfo cp = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = family};
    CHECK(vkCreateCommandPool(c->device, &cp, NULL, &c->commands));
    VkCommandBufferAllocateInfo ca = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    CHECK(vkAllocateCommandBuffers(c->device, &ca, &c->cmd));
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    CHECK(vkBeginCommandBuffer(c->cmd, &begin));
    c->profile_mode = getenv("CITRON_PROFILE_PROMPT") ? 1 : 0;
    const char *width = getenv("CITRON_PROFILE_VERIFY_WIDTH");
    if (width) {
        // Match Qwen4VerifierGraph::WIDTH_MODES for the recorded windows.
        static const uint8_t modes[] = {2,16,3,17,18,19,4};
        if (width[0] < '2' || width[0] > '8' || width[1]) { rc = VK_ERROR_INITIALIZATION_FAILED; goto fail; }
        c->profile_mode = modes[width[0] - '2'];
    }
    c->timestamp_ns = timestamps ? props.limits.timestampPeriod : 0;
    if (timestamps && (profile_decode || getenv("CITRON_PROFILE") || c->profile_mode)) {
        VkQueryPoolCreateInfo query = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = MAX_TIMESTAMPS};
        CHECK(vkCreateQueryPool(c->device, &query, NULL, &c->timers));
        if (c->profile_mode == 0) vkCmdResetQueryPool(c->cmd, c->timers, 0, MAX_TIMESTAMPS);
    }
    vkCmdBindPipeline(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipelines[0]);
    *out = c;
    return VK_SUCCESS;
fail:
    citron_free(c);
    return rc;
}

uint32_t citron_mapped_bytes(Compute *c) { return c->mapped_bytes; }

/* VRAM of the device-local heaps: out[0] in use (all processes on Windows, per VK_EXT_memory_budget),
 * out[1] this process's budget, out[2] heap size. Returns 0 without the extension (out[2] still set). */
int citron_vram(Compute *c, uint64_t out[3]) {
    out[0] = out[1] = out[2] = 0;
    uint32_t n = 0;
    int budget_ext = 0;
    vkEnumerateDeviceExtensionProperties(c->gpu, NULL, &n, NULL);
    VkExtensionProperties *ext = calloc(n ? n : 1, sizeof(*ext));
    if (ext) {
        vkEnumerateDeviceExtensionProperties(c->gpu, NULL, &n, ext);
        for (uint32_t i = 0; i < n; ++i) budget_ext |= !strcmp(ext[i].extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
        free(ext);
    }
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 props = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
        .pNext = budget_ext ? &budget : NULL};
    vkGetPhysicalDeviceMemoryProperties2(c->gpu, &props);
    for (uint32_t i = 0; i < props.memoryProperties.memoryHeapCount; ++i) {
        if (!(props.memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)) continue;
        out[2] += props.memoryProperties.memoryHeaps[i].size;
        if (budget_ext) { out[0] += budget.heapUsage[i]; out[1] += budget.heapBudget[i]; }
    }
    return budget_ext;
}
void *citron_mapped(Compute *c) { return c->mapped; }
const char *citron_device_name(Compute *c) { return c->name; }

static void barrier(Compute *c, VkPipelineStageFlags dst, VkAccessFlags access) {
    VkMemoryBarrier b = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = access};
    vkCmdPipelineBarrier(c->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, dst, 0, 1, &b, 0, NULL, 0, NULL);
}

void citron_dispatch(Compute *c, const uint32_t params[4], uint32_t groups) {
    vkCmdBindDescriptorSets(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->layout, 0, 1, &c->set, 0, NULL);
    vkCmdPushConstants(c->cmd, c->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, params);
    vkCmdDispatch(c->cmd, groups, 1, 1);
    barrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

static void record_grid(Compute *c, uint32_t kernel, const uint32_t params[16], uint32_t groups, uint32_t batch, uint32_t depth, int join) {
    int timed = c->profile_mode == c->recording_mode && c->timers && c->timed_dispatches < MAX_TIMESTAMPS / 2;
    if (timed) vkCmdWriteTimestamp(c->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c->timers, 2*c->timed_dispatches);
    vkCmdBindPipeline(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipelines[kernel]);
    vkCmdBindDescriptorSets(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->layout, 0, 1, &c->set, 0, NULL);
    vkCmdPushConstants(c->cmd, c->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 64, params);
    vkCmdDispatch(c->cmd, groups, batch, depth);
    if (join) barrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    if (timed) vkCmdWriteTimestamp(c->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c->timers, 2*c->timed_dispatches++ + 1);
}

void citron_record_grid(Compute *c, uint32_t kernel, const uint32_t params[16], uint32_t groups, uint32_t batch, uint32_t depth) {
    record_grid(c,kernel,params,groups,batch,depth,1);
}

// The following independent dispatch provides the barrier for both grids.
void citron_record_grid_unjoined(Compute *c, uint32_t kernel, const uint32_t params[16], uint32_t groups, uint32_t batch, uint32_t depth) {
    record_grid(c,kernel,params,groups,batch,depth,0);
}

void citron_record(Compute *c, uint32_t kernel, const uint32_t params[16], uint32_t groups) {
    citron_record_grid(c, kernel, params, groups, 1, 1);
}

static void memory_barrier(VkCommandBuffer cmd, VkPipelineStageFlags src, VkAccessFlags src_access,
                           VkPipelineStageFlags dst, VkAccessFlags dst_access) {
    VkMemoryBarrier b = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = src_access,
        .dstAccessMask = dst_access};
    vkCmdPipelineBarrier(cmd, src, dst, 0, 1, &b, 0, NULL, 0, NULL);
}

// Upload the initialized arena once. Only the per-token input and output ranges
// cross the host bus on replay. The other callers can still use a mapped arena.
/* Where an arena's working copy lives: 0 VRAM, 1 system RAM the GPU reads over PCIe, 2 VRAM and
 * system RAM if VRAM is full. Windows does not page a full card out like Linux does, so a group that
 * does not fit fails with VK_ERROR_OUT_OF_DEVICE_MEMORY instead of running slower. */
static int memory_type(Compute *c, uint32_t bits, int host) {
    VkPhysicalDeviceMemoryProperties mem;
    vkGetPhysicalDeviceMemoryProperties(c->gpu, &mem);
    int best = -1, best_score = -1;
    for (uint32_t i = 0; i < mem.memoryTypeCount; ++i) {
        VkMemoryPropertyFlags f = mem.memoryTypes[i].propertyFlags;
        if (!(bits & (1u << i))) continue;
        int local = (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
        int visible = (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
        int cached = (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;
        int score;
        if (!host) score = local ? 2 + !visible : -1;   /* plain VRAM first, then the BAR window */
        else score = !local && visible ? 2 + !cached : -1; /* write-combined system RAM reads fastest from the GPU */
        if (score > best_score) { best = (int)i; best_score = score; }
    }
    return best;
}

static int allocate_local_in(Compute *c, int host) {
    VkResult rc;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = c->bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    CHECK(vkCreateBuffer(c->device, &bi, NULL, &c->local_buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c->device, c->local_buffer, &req);
    int type = memory_type(c, req.memoryTypeBits, host);
    if (type < 0) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
    VkMemoryAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size, .memoryTypeIndex = (uint32_t)type};
    CHECK(vkAllocateMemory(c->device, &alloc, NULL, &c->local_memory));
    CHECK(vkBindBufferMemory(c->device, c->local_buffer, c->local_memory, 0));
    c->local_in_host = host;
    return VK_SUCCESS;
fail:
    if (c->local_memory) { vkFreeMemory(c->device, c->local_memory, NULL); c->local_memory = VK_NULL_HANDLE; }
    if (c->local_buffer) { vkDestroyBuffer(c->device, c->local_buffer, NULL); c->local_buffer = VK_NULL_HANDLE; }
    return rc;
}

/* Split arena: one sparse buffer whose pages live in VRAM, except the pages that lie wholly inside
 * c->split_ranges, which live in system RAM. Shaders see one ordinary storage buffer. */
static int allocate_local_split(Compute *c) {
    VkResult rc;
    uint8_t *host_page = NULL;
    VkSparseMemoryBind *binds = NULL;
    if (!c->sparse) return VK_ERROR_FEATURE_NOT_PRESENT;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT,
        .size = c->bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    CHECK(vkCreateBuffer(c->device, &bi, NULL, &c->local_buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c->device, c->local_buffer, &req);
    int vram = memory_type(c, req.memoryTypeBits, 0), host = memory_type(c, req.memoryTypeBits, 1);
    if (vram < 0 || host < 0 || !req.alignment) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
    uint64_t page = req.alignment, pages = (req.size + page - 1) / page;
    host_page = calloc(pages, 1);
    binds = calloc(pages, sizeof(*binds));
    free(c->page_host); free(c->page_memory_offset);
    c->page_host = calloc(pages, 1);
    c->page_memory_offset = calloc(pages, sizeof(uint64_t));
    c->page_size = page; c->page_count = pages;
    if (!host_page || !binds || !c->page_host || !c->page_memory_offset) { rc = VK_ERROR_OUT_OF_HOST_MEMORY; goto fail; }
    for (uint32_t i = 0; i < c->split_count; ++i) {
        uint64_t first = (c->split_ranges[2*i] + page - 1) / page, last = c->split_ranges[2*i+1] / page;
        for (uint64_t p = first; p < last && p < pages; ++p) host_page[p] = 1;
    }
    uint64_t host_bytes = 0;
    for (uint64_t p = 0; p < pages; ++p) host_bytes += host_page[p] ? page : 0;
    uint64_t vram_bytes = pages * page - host_bytes;
    if (vram_bytes) {
        VkMemoryAllocateInfo a = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = vram_bytes, .memoryTypeIndex = (uint32_t)vram};
        CHECK(vkAllocateMemory(c->device, &a, NULL, &c->local_memory));
    }
    if (host_bytes) {
        VkMemoryAllocateInfo a = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = host_bytes, .memoryTypeIndex = (uint32_t)host};
        CHECK(vkAllocateMemory(c->device, &a, NULL, &c->host_memory));
    }
    uint32_t n = 0;
    uint64_t vram_cursor = 0, host_cursor = 0;
    for (uint64_t p = 0; p < pages;) {
        uint64_t q = p;
        while (q < pages && host_page[q] == host_page[p]) ++q;
        uint64_t bytes = (q - p) * page;
        int in_host = host_page[p];
        binds[n++] = (VkSparseMemoryBind){.resourceOffset = p * page, .size = bytes,
            .memory = in_host ? c->host_memory : c->local_memory, .memoryOffset = in_host ? host_cursor : vram_cursor};
        for (uint64_t r = p; r < q; ++r) {
            c->page_host[r] = (uint8_t)in_host;
            c->page_memory_offset[r] = (in_host ? host_cursor : vram_cursor) + (r - p) * page;
        }
        if (in_host) host_cursor += bytes; else vram_cursor += bytes;
        p = q;
    }
    VkSparseBufferMemoryBindInfo buffer_binds = {.buffer = c->local_buffer, .bindCount = n, .pBinds = binds};
    VkBindSparseInfo info = {.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO, .bufferBindCount = 1, .pBufferBinds = &buffer_binds};
    CHECK(vkQueueBindSparse(c->queue, 1, &info, VK_NULL_HANDLE));
    CHECK(vkQueueWaitIdle(c->queue));
    free(host_page);
    free(binds);
    c->host_bytes = host_bytes;
    c->local_in_host = 0;
    return VK_SUCCESS;
fail:
    free(host_page);
    free(binds);
    if (c->local_memory) { vkFreeMemory(c->device, c->local_memory, NULL); c->local_memory = VK_NULL_HANDLE; }
    if (c->host_memory) { vkFreeMemory(c->device, c->host_memory, NULL); c->host_memory = VK_NULL_HANDLE; }
    if (c->local_buffer) { vkDestroyBuffer(c->device, c->local_buffer, NULL); c->local_buffer = VK_NULL_HANDLE; }
    return rc;
}

/* 1 and the sparse page size when split arenas can put pages in system RAM on this device. */
int citron_sparse_probe(Compute *c, uint64_t *page) {
    *page = 0;
    if (!c->sparse) return 0;
    VkBuffer probe;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT,
        .size = 1 << 20, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    if (vkCreateBuffer(c->device, &bi, NULL, &probe) != VK_SUCCESS) return 0;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c->device, probe, &req);
    vkDestroyBuffer(c->device, probe, NULL);
    if (memory_type(c, req.memoryTypeBits, 0) < 0 || memory_type(c, req.memoryTypeBits, 1) < 0 || !req.alignment) return 0;
    *page = req.alignment;
    return 1;
}

uint64_t citron_host_bytes(Compute *c) { return c->local_in_host ? c->bytes : c->host_bytes; }

/* After horrified-dev/citron 014c27c and 4c757bb. Pages of a split arena trade places: for each [a, b, bytes]
   (whole pages), the contents of a and b are swapped through a small VRAM buffer, then so is the memory behind
   them, so each range keeps its own contents and only where it lives changes. The GPU must be idle. A range
   that moves from system RAM to VRAM is read faster afterwards; no result changes. */
int citron_exchange_ready(Compute *c) {
    if (!c->page_host || !c->local_buffer) return VK_ERROR_FEATURE_NOT_PRESENT;
    c = c->exchange_root;
    if (c->exchange_buffer) return VK_SUCCESS;
    VkResult rc;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = c->exchange_bytes,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    CHECK(vkCreateBuffer(c->device, &bi, NULL, &c->exchange_buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c->device, c->exchange_buffer, &req);
    int type = memory_type(c, req.memoryTypeBits, 0);
    if (type < 0) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
    VkMemoryAllocateInfo a = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size, .memoryTypeIndex = (uint32_t)type};
    CHECK(vkAllocateMemory(c->device, &a, NULL, &c->exchange_memory));
    CHECK(vkBindBufferMemory(c->device, c->exchange_buffer, c->exchange_memory, 0));
    return VK_SUCCESS;
fail:
    if (c->exchange_buffer) vkDestroyBuffer(c->device, c->exchange_buffer, NULL);
    if (c->exchange_memory) vkFreeMemory(c->device, c->exchange_memory, NULL);
    c->exchange_buffer = VK_NULL_HANDLE;
    c->exchange_memory = VK_NULL_HANDLE;
    return rc;
}

typedef struct { uint64_t start, end; } ExchangeSpan;

static int exchange_span_compare(const void *pa, const void *pb) {
    const ExchangeSpan *a = pa, *b = pb;
    return (a->start > b->start) - (a->start < b->start);
}

/* Never reorder exchanges that touch the same virtual range. */
static int exchange_ranges_disjoint(const uint64_t *triples, uint32_t count) {
    if (count < 2) return 1;
    ExchangeSpan *spans = calloc((size_t)count * 2, sizeof(*spans));
    if (!spans) return 0;
    for (uint32_t i = 0; i < count; ++i) {
        uint64_t a = triples[3*i], b = triples[3*i+1], n = triples[3*i+2];
        spans[2*i] = (ExchangeSpan){a, a+n};
        spans[2*i+1] = (ExchangeSpan){b, b+n};
    }
    qsort(spans, (size_t)count * 2, sizeof(*spans), exchange_span_compare);
    int ok = 1;
    for (size_t i = 1; i < (size_t)count * 2; ++i) {
        if (spans[i-1].end > spans[i].start) { ok = 0; break; }
    }
    free(spans);
    return ok;
}

static void record_grouped_exchange(VkCommandBuffer cmd, VkBuffer local, VkBuffer scratch,
                                    uint64_t capacity, const uint64_t *triples, uint32_t count) {
    enum { MAX_COPIES = 128 };
    VkBufferCopy out[MAX_COPIES], across[MAX_COPIES], back[MAX_COPIES];
    uint32_t next = 0;
    uint64_t done = 0;
    const VkAccessFlags both = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    while (next < count) {
        uint64_t used = 0;
        uint32_t k = 0;
        while (next < count && k < MAX_COPIES && used < capacity) {
            uint64_t a = triples[3*next] + done, b = triples[3*next+1] + done;
            uint64_t left = triples[3*next+2] - done;
            uint64_t n = left < capacity-used ? left : capacity-used;
            out[k] = (VkBufferCopy){a,used,n};
            across[k] = (VkBufferCopy){b,a,n};
            back[k] = (VkBufferCopy){used,b,n};
            ++k;
            used += n;
            if (n == left) { ++next; done = 0; } else done += n;
        }
        vkCmdCopyBuffer(cmd, local, scratch, k, out);
        memory_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, both, VK_PIPELINE_STAGE_TRANSFER_BIT, both);
        vkCmdCopyBuffer(cmd, local, local, k, across);
        memory_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, both, VK_PIPELINE_STAGE_TRANSFER_BIT, both);
        vkCmdCopyBuffer(cmd, scratch, local, k, back);
        memory_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, both, VK_PIPELINE_STAGE_TRANSFER_BIT, both);
    }
}

int citron_exchange_ranges(Compute *c, const uint64_t *triples, uint32_t count) {
    VkResult rc = citron_exchange_ready(c);
    if (rc != VK_SUCCESS) return rc;
    Compute *scratch = c->exchange_root;
    uint64_t exchange_bytes = scratch->exchange_bytes;
    uint64_t page = c->page_size;
    for (uint32_t i = 0; i < count; ++i) {
        uint64_t a = triples[3*i], b = triples[3*i+1], n = triples[3*i+2];
        if (a % page || b % page || n % page || !n || (a + n) / page > c->page_count || (b + n) / page > c->page_count ||
            (a < b + n && b < a + n)) return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkCommandBuffer tmp;
    VkCommandBufferAllocateInfo ca = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    CHECK(vkAllocateCommandBuffers(c->device, &ca, &tmp));
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    CHECK(vkBeginCommandBuffer(tmp, &begin));
    const char *grouped = getenv("CITRON_EXCHANGE_GROUP");
    uint64_t exchange_total = 0;
    for (uint32_t i = 0; i < count; ++i) exchange_total += triples[3*i+2];
    int batch = grouped && (!strcmp(grouped,"1") ||
                           ((!strcmp(grouped,"large") || !strcmp(grouped,"guarded")) && exchange_total >= (48u << 20)));
    uint64_t sequential_bytes = grouped && !strcmp(grouped,"guarded") ? (4u << 20) : exchange_bytes;
    if (batch && exchange_ranges_disjoint(triples,count)) {
        record_grouped_exchange(tmp,c->local_buffer,scratch->exchange_buffer,exchange_bytes,triples,count);
    } else for (uint32_t i = 0; i < count; ++i) {
        uint64_t a = triples[3*i], b = triples[3*i+1], n = triples[3*i+2];
        for (uint64_t done = 0; done < n; done += sequential_bytes) {
            uint64_t len = n - done < sequential_bytes ? n - done : sequential_bytes;
            VkBufferCopy to_scratch = {a + done, 0, len}, b_to_a = {b + done, a + done, len}, scratch_to_b = {0, b + done, len};
            vkCmdCopyBuffer(tmp, c->local_buffer, scratch->exchange_buffer, 1, &to_scratch);
            memory_barrier(tmp, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
            vkCmdCopyBuffer(tmp, c->local_buffer, c->local_buffer, 1, &b_to_a);
            memory_barrier(tmp, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
            vkCmdCopyBuffer(tmp, scratch->exchange_buffer, c->local_buffer, 1, &scratch_to_b);
            memory_barrier(tmp, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        }
    }
    memory_barrier(tmp, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
    CHECK(vkEndCommandBuffer(tmp));
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &tmp};
    CHECK(vkQueueSubmit(c->queue, 1, &submit, VK_NULL_HANDLE));
    CHECK(vkQueueWaitIdle(c->queue));
    vkFreeCommandBuffers(c->device, c->commands, 1, &tmp);
    /* The memory follows the contents: one bind per page of both sides. */
    uint64_t total = 0;
    for (uint32_t i = 0; i < count; ++i) total += 2 * (triples[3*i+2] / page);
    VkSparseMemoryBind *binds = calloc(total ? total : 1, sizeof(*binds));
    if (!binds) return VK_ERROR_OUT_OF_HOST_MEMORY;
    uint32_t m = 0;
    for (uint32_t i = 0; i < count; ++i) {
        uint64_t pa = triples[3*i] / page, pb = triples[3*i+1] / page, pages = triples[3*i+2] / page;
        for (uint64_t k = 0; k < pages; ++k) {
            uint8_t h = c->page_host[pa+k]; uint64_t o = c->page_memory_offset[pa+k];
            c->page_host[pa+k] = c->page_host[pb+k]; c->page_memory_offset[pa+k] = c->page_memory_offset[pb+k];
            c->page_host[pb+k] = h; c->page_memory_offset[pb+k] = o;
        }
        /* The two destination spans are distinct. Within each one coalesce
           adjacent pages only if their backing allocation and offsets agree. */
        const uint64_t first_page[2] = {pa, pb};
        for (int side = 0; side < 2; ++side) {
            uint32_t first_bind = m;
            for (uint64_t k = 0; k < pages; ++k) {
                uint64_t q = first_page[side] + k;
                VkDeviceMemory memory = c->page_host[q] ? c->host_memory : c->local_memory;
                VkDeviceSize offset = c->page_memory_offset[q];
                if (m > first_bind && binds[m-1].memory == memory &&
                    binds[m-1].memoryOffset + binds[m-1].size == offset) {
                    binds[m-1].size += page;
                } else {
                    binds[m++] = (VkSparseMemoryBind){.resourceOffset = q * page, .size = page,
                        .memory = memory, .memoryOffset = offset};
                }
            }
        }
    }
    VkSparseBufferMemoryBindInfo buffer_binds = {.buffer = c->local_buffer, .bindCount = m, .pBinds = binds};
    VkBindSparseInfo info = {.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO, .bufferBindCount = 1, .pBufferBinds = &buffer_binds};
    rc = vkQueueBindSparse(c->queue, 1, &info, VK_NULL_HANDLE);
    if (rc == VK_SUCCESS) rc = vkQueueWaitIdle(c->queue);
    free(binds);
    return rc;
fail:
    return rc;
}

/* 1 when the page at this byte offset of a split arena is in system RAM, 0 in VRAM, -1 unknown. */
int citron_page_in_host(Compute *c, uint64_t offset) {
    if (!c->page_host || !c->page_size || offset / c->page_size >= c->page_count) return -1;
    return c->page_host[offset / c->page_size];
}

static int allocate_local_placed(Compute *c, int place) {
    if (place == 3) return allocate_local_split(c);
    if (place == 1) return allocate_local_in(c, 1);
    int rc = allocate_local_in(c, 0);
    if (rc == VK_ERROR_OUT_OF_DEVICE_MEMORY && place == 2) rc = allocate_local_in(c, 1);
    return rc;
}

int citron_local_in_host(Compute *c) { return c->local_in_host; }

// Recurrent-depth passes share weights in the owner's buffer. Each pass
// initializes only its disjoint region for state, parameters, and scratch.
int citron_upload_region(Compute *c, Compute *owner, uint32_t offset) {
    VkResult rc;
    if (offset >= c->bytes || c->local_buffer) return VK_ERROR_INITIALIZATION_FAILED;
    if (owner) {
        if (!owner->local_buffer || owner->device != c->device || c->bytes > owner->bytes)
            return VK_ERROR_INITIALIZATION_FAILED;
        c->local_buffer = owner->local_buffer;
        c->borrows_local = 1;
        c->local_in_host = owner->local_in_host;
    } else {
        CHECK(allocate_local_placed(c, c->place));
    }
    VkDescriptorBufferInfo db = {c->local_buffer, 0, c->bytes};
    VkWriteDescriptorSet write = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = c->set, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &db};
    vkUpdateDescriptorSets(c->device, 1, &write, 0, NULL);
    if (!c->kv_separate) {
        for (uint32_t b = 8; b <= 9; ++b) {
            write.dstBinding = b;
            vkUpdateDescriptorSets(c->device, 1, &write, 0, NULL);
        }
    }
    VkCommandBuffer tmp;
    VkCommandBufferAllocateInfo ca = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    CHECK(vkAllocateCommandBuffers(c->device, &ca, &tmp));
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    CHECK(vkBeginCommandBuffer(tmp, &begin));
    VkBufferCopy copy = {offset, offset, c->bytes-offset};
    vkCmdCopyBuffer(tmp, c->buffer, c->local_buffer, 1, &copy);
    memory_barrier(tmp, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    CHECK(vkEndCommandBuffer(tmp));
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &tmp};
    CHECK(vkQueueSubmit(c->queue, 1, &submit, VK_NULL_HANDLE));
    CHECK(vkQueueWaitIdle(c->queue));
    vkFreeCommandBuffers(c->device, c->commands, 1, &tmp);
    return VK_SUCCESS;
fail:
    return rc;
}

int citron_upload(Compute *c) { return citron_upload_region(c, NULL, 0); }
int citron_upload_placed(Compute *c, int place) { c->place = place; return citron_upload_region(c, NULL, 0); }

/* ranges: count pairs of [start, end) byte offsets to keep in system RAM. */
int citron_upload_split(Compute *c, const uint64_t *ranges, uint32_t count) {
    free(c->split_ranges);
    c->split_ranges = malloc((size_t)count * 2 * sizeof(uint64_t) + 1);
    if (!c->split_ranges) return VK_ERROR_OUT_OF_HOST_MEMORY;
    if (count) memcpy(c->split_ranges, ranges, (size_t)count * 2 * sizeof(uint64_t));
    c->split_count = count;
    c->place = 3;
    return citron_upload_region(c, NULL, 0);
}

#ifdef _WIN32
// Dedicated VRAM that all processes use on the adapter with this LUID, from
// the "GPU Adapter Memory" performance counter. The driver's heap budget
// does not subtract it, and allocations beyond the difference fail.
static uint64_t adapter_usage(const uint8_t luid[VK_LUID_SIZE]) {
    LUID id;
    memcpy(&id, luid, sizeof(id));
    wchar_t path[128];
    swprintf(path, 128, L"\\GPU Adapter Memory(luid_0x%08lX_0x%08lX_phys_0)\\Dedicated Usage",
             (unsigned long)id.HighPart, (unsigned long)id.LowPart);
    PDH_HQUERY query;
    PDH_HCOUNTER counter;
    PDH_FMT_COUNTERVALUE value;
    uint64_t bytes = 0;
    if (PdhOpenQueryW(NULL, 0, &query) != ERROR_SUCCESS) return 0;
    if (PdhAddEnglishCounterW(query, path, 0, &counter) == ERROR_SUCCESS &&
        PdhCollectQueryData(query) == ERROR_SUCCESS &&
        PdhGetFormattedCounterValue(counter, PDH_FMT_LARGE, NULL, &value) == ERROR_SUCCESS)
        bytes = (uint64_t)value.largeValue;
    PdhCloseQuery(query);
    return bytes;
}
#endif

// Device-local heap budget of the selected GPU and the VRAM other processes
// already use (Windows only; RADV's budget already subtracts it).
int citron_device_memory(int gpu_index, uint64_t *budget, uint64_t *used, char device_error[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 128]) {
    device_error[0] = 0;
    *budget = *used = 0;
    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3};
    VkInstanceCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
    VkInstance instance;
    VkResult rc = vkCreateInstance(&ii, NULL, &instance);
    if (rc != VK_SUCCESS) return rc;
    VkPhysicalDevice gpu;
    VkPhysicalDeviceProperties props;
    rc = select_gpu(instance, gpu_index, &gpu, &props, device_error);
    if (rc == VK_SUCCESS) {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT mb = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 mem = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, .pNext = &mb};
        vkGetPhysicalDeviceMemoryProperties2(gpu, &mem);
        for (uint32_t h = 0; h < mem.memoryProperties.memoryHeapCount; ++h)
            if ((mem.memoryProperties.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) && mb.heapBudget[h] > *budget)
                *budget = mb.heapBudget[h];
#ifdef _WIN32
        VkPhysicalDeviceIDProperties id = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        VkPhysicalDeviceProperties2 p2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &id};
        vkGetPhysicalDeviceProperties2(gpu, &p2);
        if (id.deviceLUIDValid) *used = adapter_usage(id.deviceLUID);
#endif
    }
    vkDestroyInstance(instance, NULL);
    return rc;
}

// Keep this group's K/V cache in host-cached system memory, zeroed, and bind
// it at binding 8. The GPU reads the selected positions over PCIe.
int citron_kv_buffer(Compute *c, uint32_t bytes, uint32_t stage_bytes) {
    VkResult rc;
    if (!bytes || c->kv_separate || c->local_buffer) return VK_ERROR_INITIALIZATION_FAILED;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    CHECK(vkCreateBuffer(c->device, &bi, NULL, &c->kv_buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c->device, c->kv_buffer, &req);
    VkPhysicalDeviceMemoryProperties mem;
    vkGetPhysicalDeviceMemoryProperties(c->gpu, &mem);
    VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    uint32_t i = 0;
    while (i < mem.memoryTypeCount && (!(req.memoryTypeBits & (1u << i)) ||
           (mem.memoryTypes[i].propertyFlags & want) != want ||
           (mem.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))) ++i;
    if (i == mem.memoryTypeCount) return VK_ERROR_FEATURE_NOT_PRESENT;
    VkMemoryAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size, .memoryTypeIndex = i};
    CHECK(vkAllocateMemory(c->device, &alloc, NULL, &c->kv_memory));
    CHECK(vkBindBufferMemory(c->device, c->kv_buffer, c->kv_memory, 0));
    CHECK(vkMapMemory(c->device, c->kv_memory, 0, bytes, 0, &c->kv_mapped));
    memset(c->kv_mapped, 0, bytes);
    c->kv_bytes = bytes;
    VkDescriptorBufferInfo db = {c->kv_buffer, 0, bytes};
    VkWriteDescriptorSet write = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = c->set, .dstBinding = 8,
        .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &db};
    vkUpdateDescriptorSets(c->device, 1, &write, 0, NULL);
    // Prefill attention reads a VRAM copy that kv_stage_copy refills from
    // the host cache before each layer. Later groups reuse the first one.
    if (stage_bytes) {
        if (stage_bytes < bytes) return VK_ERROR_INITIALIZATION_FAILED;
        if (!c->kv_stage || c->kv_stage_bytes < stage_bytes) {
            VkBufferCreateInfo si = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = stage_bytes,
                .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT};
            CHECK(vkCreateBuffer(c->device, &si, NULL, &c->kv_stage));
            vkGetBufferMemoryRequirements(c->device, c->kv_stage, &req);
            i = 0;
            while (i < mem.memoryTypeCount && (!(req.memoryTypeBits & (1u << i)) ||
                   !(mem.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))) ++i;
            if (i == mem.memoryTypeCount) return VK_ERROR_FEATURE_NOT_PRESENT;
            VkMemoryAllocateInfo sa = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                .allocationSize = req.size, .memoryTypeIndex = i};
            CHECK(vkAllocateMemory(c->device, &sa, NULL, &c->kv_stage_memory));
            CHECK(vkBindBufferMemory(c->device, c->kv_stage, c->kv_stage_memory, 0));
            c->kv_stage_bytes = stage_bytes;
            c->owns_stage = 1;
        }
        db = (VkDescriptorBufferInfo){c->kv_stage, 0, c->kv_stage_bytes};
    }
    write.dstBinding = 9;
    vkUpdateDescriptorSets(c->device, 1, &write, 0, NULL);
    c->kv_separate = 1;
    return VK_SUCCESS;
fail:
    return rc;
}

// Once the device copy is ready, replace the upload allocation with just
// the host-visible ranges used by the recorded command buffers.
int citron_compact_staging(Compute *c,const uint64_t *ranges,uint32_t count) {
    if (!count || !c->local_buffer || c->spans) return VK_ERROR_INITIALIZATION_FAILED;
    TransferSpan *spans=calloc(count,sizeof(*spans));
    if (!spans) return VK_ERROR_OUT_OF_HOST_MEMORY;
    c->spans=spans;
    uint32_t bytes=0;
    for (uint32_t i=0;i<count;i++) {
        uint64_t start=ranges[2*i],length=ranges[2*i+1];
        uint32_t limit=start>>32 ? c->workspace_bytes : c->bytes;
        uint32_t offset=(uint32_t)start;
        if (start>>33 || !length || offset>limit || length>limit-offset || length>UINT32_MAX-bytes ||
            (i && start<spans[i-1].device+spans[i-1].bytes)) return VK_ERROR_INITIALIZATION_FAILED;
        spans[i]=(TransferSpan){start,length,bytes};
        bytes+=length;
    }
    if (c->host_table_bytes > UINT32_MAX-bytes) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    c->host_table_offset=bytes;
    VkBuffer upload=c->buffer;
    VkDeviceMemory allocation=c->memory;
    void *mapped=c->mapped;
    c->buffer=VK_NULL_HANDLE;
    c->memory=VK_NULL_HANDLE;
    c->mapped=NULL;
    VkResult rc=create_mapped_buffer(c,bytes+c->host_table_bytes,1);
    if (rc==VK_SUCCESS)
        for (uint32_t i=0;i<count;i++)
            if (!(spans[i].device>>32))
                memcpy((char *)c->mapped+spans[i].host,(char *)mapped+spans[i].device,spans[i].bytes);
    vkUnmapMemory(c->device,allocation);
    vkDestroyBuffer(c->device,upload,NULL);
    vkFreeMemory(c->device,allocation,NULL);
    if (rc==VK_SUCCESS && c->host_table_bytes) {
        VkDescriptorBufferInfo db={c->buffer,0,bytes+c->host_table_bytes};
        VkWriteDescriptorSet write={.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,.dstSet=c->set,.dstBinding=1,
            .descriptorCount=1,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.pBufferInfo=&db};
        vkUpdateDescriptorSets(c->device,1,&write,0,NULL);
    }
    c->span_count=count;
    return rc;
}

uint32_t citron_host_table_offset(Compute *c) { return c->host_table_offset; }

static uint32_t transfer_offset(Compute *c,uint64_t offset,uint32_t bytes) {
    if (!c->spans) return offset;
    for (uint32_t i=0;i<c->span_count;i++) {
        TransferSpan r=c->spans[i];
        uint64_t delta=offset-r.device;
        if (delta<=r.bytes && bytes<=r.bytes-delta) return r.host+delta;
    }
    return UINT32_MAX;
}

void *citron_transfer_address(Compute *c,uint64_t offset,uint32_t bytes) {
    if (!c->spans && (offset > c->mapped_bytes || bytes > c->mapped_bytes - offset)) return NULL;
    uint32_t host=transfer_offset(c,offset,bytes);
    return host==UINT32_MAX ? NULL : (char *)c->mapped+host;
}

// Prompt-cache transfers of a host K/V cache: it is mapped, so after the
// queue drains a copy is a memcpy.
int citron_transfer_host_kv(Compute *c, uint32_t offset, void *data, uint32_t bytes, int upload) {
    if (!c->kv_separate || (offset & 3) || offset > c->kv_bytes || bytes > c->kv_bytes - offset)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkResult rc = vkQueueWaitIdle(c->queue);
    if (rc != VK_SUCCESS) return rc;
    if (upload) memcpy((char *)c->kv_mapped + offset, data, bytes);
    else memcpy(data, (char *)c->kv_mapped + offset, bytes);
    return VK_SUCCESS;
}

// Copy one chunk of occupied KV rows between the device and mapped staging.
int citron_transfer_kv(Compute *c, uint32_t offset, uint32_t scratch, uint32_t n, int upload) {
    uint32_t host = transfer_offset(c, scratch, n);
    if (host == UINT32_MAX || !n || ((n | offset) & 3) ||
        offset > c->bytes || n > c->bytes - offset) return VK_ERROR_INITIALIZATION_FAILED;
    VkCommandBuffer cmd;
    VkCommandBufferAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    VkResult rc = vkAllocateCommandBuffers(c->device, &alloc, &cmd);
    if (rc != VK_SUCCESS) return rc;
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    rc = vkBeginCommandBuffer(cmd, &begin);
    if (rc == VK_SUCCESS) {
        memory_barrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                       VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        VkBufferCopy copy = {upload ? host : offset, upload ? offset : host, n};
        vkCmdCopyBuffer(cmd, upload ? c->buffer : c->local_buffer, upload ? c->local_buffer : c->buffer, 1, &copy);
        memory_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_MEMORY_READ_BIT);
        rc = vkEndCommandBuffer(cmd);
    }
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd};
    if (rc == VK_SUCCESS) rc = vkQueueSubmit(c->queue, 1, &submit, VK_NULL_HANDLE);
    if (rc == VK_SUCCESS) rc = vkQueueWaitIdle(c->queue);
    vkFreeCommandBuffers(c->device, c->commands, 1, &cmd);
    return rc;
}

// Upload n input ranges with one barrier on each side, rather than one per
// range: a run's inputs (tokens, positions, PLE rows, rotary positions...)
// are recorded together.
void citron_inputs(Compute *c, const uint64_t *offsets, const uint32_t *bytes, unsigned n) {
    VkBufferCopy local[16], shared[16];
    unsigned nlocal = 0, nshared = 0;
    if (n > 16) { c->invalid_transfer=1; return; }
    for (unsigned i = 0; i < n; ++i) {
        uint32_t host=transfer_offset(c,offsets[i],bytes[i]);
        if (host==UINT32_MAX) { c->invalid_transfer=1; return; }
        VkBufferCopy copy = {host, (uint32_t)offsets[i], bytes[i]};
        if (offsets[i] >> 32) shared[nshared++] = copy; else local[nlocal++] = copy;
    }
    // A shared input may reuse bytes just read by the preceding group's
    // compute dispatches or residual copy. Order the overwrite after both.
    if (nshared)
        memory_barrier(c->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    if (nlocal) vkCmdCopyBuffer(c->cmd, c->buffer, c->local_buffer, nlocal, local);
    if (nshared) vkCmdCopyBuffer(c->cmd, c->buffer, c->workspace, nshared, shared);
    memory_barrier(c->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
}

void citron_input(Compute *c, uint64_t offset, uint32_t bytes) { citron_inputs(c, &offset, &bytes, 1); }

void citron_output(Compute *c, uint64_t offset, uint32_t bytes) {
    uint32_t host=transfer_offset(c,offset,bytes);
    if (host==UINT32_MAX) { c->invalid_transfer=1; return; }
    VkBufferCopy copy = {(uint32_t)offset, host, bytes};
    memory_barrier(c->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    vkCmdCopyBuffer(c->cmd, offset>>32 ? c->workspace : c->local_buffer, c->buffer, 1, &copy);
    memory_barrier(c->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
}

int citron_finish(Compute *c) {
    if (c->invalid_transfer) return VK_ERROR_INITIALIZATION_FAILED;
    barrier(c, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    return vkEndCommandBuffer(c->cmd);
}

int citron_run(Compute *c) {
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &c->cmd};
    VkResult rc = vkQueueSubmit(c->queue, 1, &submit, VK_NULL_HANDLE);
    return rc == VK_SUCCESS ? vkQueueWaitIdle(c->queue) : rc;
}

int citron_last_times(Compute *c, double *ms, uint32_t capacity) {
    uint64_t ticks[MAX_TIMESTAMPS];
    uint32_t n = c->timed_dispatches;
    if (!n || n > capacity) return 0;
    if (vkGetQueryPoolResults(c->device, c->timers, 0, 2*n, sizeof(ticks), ticks, sizeof(*ticks),
                              VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) return 0;
    for (uint32_t i = 0; i < n; ++i) ms[i] = (ticks[2*i+1]-ticks[2*i]) * (double)c->timestamp_ns / 1e6;
    return n;
}

// Absolute device times in ns: start and end of each timed dispatch.
int citron_last_ticks(Compute *c, double *ns, uint32_t capacity) {
    uint64_t ticks[MAX_TIMESTAMPS];
    uint32_t n = c->timed_dispatches;
    if (!n || n > capacity) return 0;
    if (vkGetQueryPoolResults(c->device, c->timers, 0, 2*n, sizeof(ticks), ticks, sizeof(*ticks),
                              VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) return 0;
    for (uint32_t i = 0; i < 2*n; ++i) ns[i] = ticks[i] * (double)c->timestamp_ns;
    return n;
}

// Bind another arena on the same device for read-only shader access.
int citron_bind_shared_buffer(Compute *dst, uint32_t binding, Compute *src) {
    if (binding < (dst->host_table_bytes ? 2u : 1u) || binding >= dst->bindings ||
        dst->device != src->device || !src->local_buffer) return VK_ERROR_INITIALIZATION_FAILED;
    VkDescriptorBufferInfo db = {src->local_buffer, 0, src->bytes};
    VkWriteDescriptorSet write = {.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet=dst->set,
        .dstBinding=binding, .descriptorCount=1, .descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo=&db};
    vkUpdateDescriptorSets(dst->device,1,&write,0,NULL);
    return VK_SUCCESS;
}

void citron_link(Compute *dst, Compute *src, uint64_t input, uint64_t output, uint32_t bytes) {
    memory_barrier(dst->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                   VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    VkBuffer source = output >> 32 ? src->workspace : src->local_buffer;
    VkBuffer target = input >> 32 ? dst->workspace : dst->local_buffer;
    uint32_t from=(uint32_t)output, to=(uint32_t)input;
    if (source == target && from == to) {
        memory_barrier(dst->cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        return;
    }
    // Overlapping tensor lifetimes are packed independently in adjacent
    // groups. Vulkan copies may not overlap, so move toward the free end.
    uint32_t step = source != target ? bytes : (from > to ? from-to : to-from);
    for (uint32_t done=0; done<bytes;) {
        uint32_t count=bytes-done < step ? bytes-done : step;
        uint32_t offset=to>from ? bytes-done-count : done;
        VkBufferCopy copy = {from+offset,to+offset,count};
        vkCmdCopyBuffer(dst->cmd, source, target, 1, &copy);
        done+=count;
        if (done<bytes)
            memory_barrier(dst->cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    }
    memory_barrier(dst->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

// Record a second schedule against the same resident weights and recurrent state.
int citron_begin_prompt(Compute *c) {
    c->decode_cmd = c->cmd;
    VkCommandBufferAllocateInfo ca = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    VkResult rc = vkAllocateCommandBuffers(c->device, &ca, &c->prompt_cmd);
    if (rc != VK_SUCCESS) return rc;
    c->cmd = c->prompt_cmd;
    c->recording_mode = 1;
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    rc = vkBeginCommandBuffer(c->cmd, &begin);
    if (rc == VK_SUCCESS && c->profile_mode == 1 && c->timers) vkCmdResetQueryPool(c->cmd, c->timers, 0, MAX_TIMESTAMPS);
    return rc;
}

// Extra reusable schedules share the resident arena (verification widths and
// state copies). Each chain submission selects the same slot in every group.
int citron_begin_extra(Compute *c, unsigned slot) {
    if (slot >= EXTRA_COMMANDS || c->extra[slot]) return VK_ERROR_INITIALIZATION_FAILED;
    if (!c->decode_cmd) c->decode_cmd = c->cmd;
    VkCommandBufferAllocateInfo ca = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    VkResult rc = vkAllocateCommandBuffers(c->device, &ca, &c->extra[slot]);
    if (rc != VK_SUCCESS) return rc;
    c->cmd = c->extra[slot];
    c->recording_mode = (int)slot + 2;
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    rc = vkBeginCommandBuffer(c->cmd, &begin);
    if (rc == VK_SUCCESS && c->profile_mode == c->recording_mode && c->timers)
        vkCmdResetQueryPool(c->cmd, c->timers, 0, MAX_TIMESTAMPS);
    return rc;
}

// The verifier copies disjoint live/saved state ranges under one dependency.
void citron_local_copies(Compute *c, const VkBufferCopy *copies, uint32_t count) {
    if (!count) return;
    memory_barrier(c->cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    vkCmdCopyBuffer(c->cmd, c->local_buffer, c->local_buffer, count, copies);
    memory_barrier(c->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
}

// Submit complete device-side schedules in order, with a single host wait for
// the result. A speculative round can restore, checkpoint and verify here.
static int run_sequence(Compute **groups, uint32_t count, const uint32_t *steps, uint32_t n) {
    if (!count || !n || n > 3) return VK_ERROR_INITIALIZATION_FAILED;
    VkCommandBuffer cmds[n * count];
    uint32_t total = 0;
    for (uint32_t s = 0; s < n; ++s) {
        uint32_t length = steps[2*s], mode = steps[2*s+1];
        if (!length || length > count || mode >= 2 + EXTRA_COMMANDS) return VK_ERROR_INITIALIZATION_FAILED;
        for (uint32_t i = 0; i < length; ++i) {
            Compute *c = groups[i];
            VkCommandBuffer cmd = mode >= 2 ? c->extra[mode-2] :
                                  mode == 1 ? c->prompt_cmd : (c->decode_cmd ? c->decode_cmd : c->cmd);
            if (!cmd) return VK_ERROR_INITIALIZATION_FAILED;
            cmds[total++] = cmd;
        }
    }
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = total, .pCommandBuffers = cmds};
    VkResult rc = vkQueueSubmit(groups[0]->queue, 1, &submit, VK_NULL_HANDLE);
    return rc == VK_SUCCESS ? vkQueueWaitIdle(groups[0]->queue) : rc;
}

int citron_run_chain(Compute **groups, uint32_t count, int mode) {
    uint32_t step[] = {count,(uint32_t)mode};
    return run_sequence(groups,count,step,1);
}

// Feature injection writes committed K/V. Queue it immediately before the
// forecast, so the CPU only waits for the completed candidate lattice.
int citron_run_draft(Compute *c, uint32_t inject_mode) {
    if (inject_mode!=2 && inject_mode!=3) return VK_ERROR_INITIALIZATION_FAILED;
    uint32_t steps[]={1,inject_mode,1,0};
    return run_sequence(&c,1,steps,2);
}

// Prefix restoration is optional and belongs to the next target read. The
// selected experts themselves are discovered entirely inside the FFN shaders.
int citron_run_target(Compute **groups, uint32_t count, int head, uint32_t mode, int restore, int checkpoint) {
    if (count < 2 || restore < -1 || (restore > 13 && restore != 24)) return VK_ERROR_INITIALIZATION_FAILED;
    uint32_t steps[6], n = 0, trunk = count-1;
    if (restore >= 0) { steps[2*n] = trunk; steps[2*n+1] = (uint32_t)restore; ++n; }
    if (checkpoint) { steps[2*n] = trunk; steps[2*n+1] = 5; ++n; }
    steps[2*n] = head ? count : trunk;
    steps[2*n+1] = mode;
    return run_sequence(groups,count,steps,n+1);
}
