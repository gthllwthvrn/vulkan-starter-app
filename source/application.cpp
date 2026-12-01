#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include "application.hpp"
#include <imgui.h>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>
#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>

struct Vec3 {
    float x = 0, y = 0, z = 0;
    Vec3() = default;
    Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
};

struct Mat4 {
    float m[16] = { 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1 };
    static Mat4 translation(const Vec3& t) { Mat4 r; r.m[12] = t.x; r.m[13] = t.y; r.m[14] = t.z; return r; }
    static Mat4 scale(const Vec3& s) { Mat4 r; r.m[0] = s.x; r.m[5] = s.y; r.m[10] = s.z; return r; }
    static Mat4 rotationX(float rad) { Mat4 r; float c = std::cos(rad), s = std::sin(rad); r.m[5] = c; r.m[6] = s; r.m[9] = -s; r.m[10] = c; return r; }
    static Mat4 rotationY(float rad) { Mat4 r; float c = std::cos(rad), s = std::sin(rad); r.m[0] = c; r.m[2] = -s; r.m[8] = s; r.m[10] = c; return r; }
    static Mat4 rotationZ(float rad) { Mat4 r; float c = std::cos(rad), s = std::sin(rad); r.m[0] = c; r.m[1] = s; r.m[4] = -s; r.m[5] = c; return r; }
    static Mat4 perspective(float fovY, float aspect, float zn, float zf) {
        Mat4 r; float t = 1.0f / std::tan(fovY * 0.5f);
        r.m[0] = t / aspect; r.m[5] = t; r.m[10] = zf / (zn - zf); r.m[11] = -1.0f; r.m[14] = (zf * zn) / (zn - zf); r.m[15] = 0.0f; return r;
    }
    static Mat4 orthographic(float left, float right, float bottom, float top, float nearPlane, float farPlane) {
        Mat4 r;
        r.m[0] = 2.0f / (right - left);
        r.m[5] = 2.0f / (top - bottom);
        r.m[10] = 1.0f / (nearPlane - farPlane);
        r.m[12] = -(right + left) / (right - left);
        r.m[13] = -(top + bottom) / (top - bottom);
        r.m[14] = nearPlane / (nearPlane - farPlane);
        return r;
    }
    static Mat4 lookAt(const Vec3& eye, const Vec3& center, const Vec3& up) {
        Vec3 f = { center.x - eye.x, center.y - eye.y, center.z - eye.z };
        float fl = std::sqrt(f.x * f.x + f.y * f.y + f.z * f.z); f.x /= fl; f.y /= fl; f.z /= fl;
        Vec3 s = { f.y * up.z - f.z * up.y, f.z * up.x - f.x * up.z, f.x * up.y - f.y * up.x };
        float sl = std::sqrt(s.x * s.x + s.y * s.y + s.z * s.z); s.x /= sl; s.y /= sl; s.z /= sl;
        Vec3 u = { s.y * f.z - s.z * f.y, s.z * f.x - s.x * f.z, s.x * f.y - s.y * f.x };
        Mat4 r;
        r.m[0] = s.x; r.m[4] = s.y; r.m[8] = s.z; r.m[1] = u.x; r.m[5] = u.y; r.m[9] = u.z;
        r.m[2] = -f.x; r.m[6] = -f.y; r.m[10] = -f.z;
        r.m[12] = -(s.x * eye.x + s.y * eye.y + s.z * eye.z); r.m[13] = -(u.x * eye.x + u.y * eye.y + u.z * eye.z); r.m[14] = (f.x * eye.x + f.y * eye.y + f.z * eye.z);
        return r;
    }
    Mat4 operator*(const Mat4& o) const {
        Mat4 r;
        for (int c = 0; c < 4; ++c) for (int row = 0; row < 4; ++row) {
            float sum = 0;
            for (int k = 0; k < 4; ++k) sum += m[k * 4 + row] * o.m[c * 4 + k];
            r.m[c * 4 + row] = sum;
        }
        return r;
    }
};

struct SceneUBO {
    Mat4 viewProj;
    float cameraPos[4];
    float dirDir[4];
    float dirColor[4];
    float ambient[4];
    int32_t pointCount;
    int32_t spotCount;
    int32_t padding[2];
};

struct ModelUBO {
    Mat4 model;
    float albedo[4];
    float specular[4];
    float padding[4];
};

struct PointLight { float pos[4]; float color[4]; };
struct SpotLight { float pos[4]; float color[4]; float dir[4]; float params[4]; };

struct PushConstants {
    Mat4 lightViewProjection;
    int32_t modelIndex;
    float time;
};

namespace {

    struct Vertex {
        float pos[3];
        float normal[3];
        float uv[2];
    };

    VkPipelineLayout       pipelineLayout = VK_NULL_HANDLE;
    VkPipeline             graphicsPipeline = VK_NULL_HANDLE;
    VkPipeline             shadowPipeline = VK_NULL_HANDLE;
    VkImage                 shadowImage = VK_NULL_HANDLE;
    VmaAllocation           shadowImageAlloc = VK_NULL_HANDLE;
    VkImageView             shadowImageView = VK_NULL_HANDLE;
    VkSampler               shadowSampler = VK_NULL_HANDLE;
    VkFormat                shadowFormat = VK_FORMAT_D32_SFLOAT;
    VkExtent2D              shadowExtent{ 2048, 2048 };
    VkDescriptorSet         floorModelDescriptorSet = VK_NULL_HANDLE;
    VkBuffer                floorModelUBO = VK_NULL_HANDLE;
    VmaAllocation           floorModelUBOAlloc = VK_NULL_HANDLE;
    ModelUBO*               floorModelUBOMapped = nullptr;
    VkBuffer                floorVertexBuffer = VK_NULL_HANDLE;
    VmaAllocation           floorVertexBufferAlloc = VK_NULL_HANDLE;
    VkBuffer                floorIndexBuffer = VK_NULL_HANDLE;
    VmaAllocation           floorIndexBufferAlloc = VK_NULL_HANDLE;
    uint32_t                floorIndexCount = 6;
    Mat4                    lightViewProjection;
    float                   shadowOrthoSize = 8.0f;
    float                   shadowDepthBias = 1.25f;
    VkDescriptorSetLayout  sceneSetLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout  modelSetLayout = VK_NULL_HANDLE;
    VkDescriptorPool       descriptorPool = VK_NULL_HANDLE;
    VkDescriptorSet        sceneDescriptorSet = VK_NULL_HANDLE;
    VkDescriptorSet        modelDescriptorSet = VK_NULL_HANDLE;

    VkBuffer       vertexBuffer = VK_NULL_HANDLE;
    VmaAllocation  vertexBufferAlloc = VK_NULL_HANDLE;
    VkBuffer       indexBuffer = VK_NULL_HANDLE;
    VmaAllocation  indexBufferAlloc = VK_NULL_HANDLE;

    VkBuffer       sceneUBO = VK_NULL_HANDLE;
    VmaAllocation  sceneUBOAlloc = VK_NULL_HANDLE;
    SceneUBO* sceneUBOMapped = nullptr;

    VkBuffer       modelUBO = VK_NULL_HANDLE;
    VmaAllocation  modelUBOAlloc = VK_NULL_HANDLE;
    ModelUBO* modelUBOMapped = nullptr;

    VkBuffer       pointLightBuffer = VK_NULL_HANDLE; VmaAllocation pointLightAlloc = VK_NULL_HANDLE; PointLight* pointLightMapped = nullptr;
    VkBuffer       spotLightBuffer = VK_NULL_HANDLE; VmaAllocation spotLightAlloc = VK_NULL_HANDLE;  SpotLight* spotLightMapped = nullptr;
    constexpr uint32_t MAX_LIGHTS = 16;

    VkImage        textureImage = VK_NULL_HANDLE;
    VmaAllocation  textureImageAlloc = VK_NULL_HANDLE;
    VkImageView    textureImageView = VK_NULL_HANDLE;
    VkSampler      textureSampler = VK_NULL_HANDLE;

    uint32_t indexCount = 0;
    int32_t pointLightCount = 1;
    int32_t spotLightCount = 1;
    float timeAccum = 0.0f;

    float cameraPos[3] = { 0.0f, 0.0f, 5.0f };
    float cameraFov = 45.0f;
    float ambientColor[3] = { 0.1f, 0.1f, 0.1f };
    float dirDir[3] = { -0.5f, -1.0f, -0.5f };
    float dirColor[3] = { 1.0f, 1.0f, 1.0f };
    float specularColor[3] = { 1.0f, 1.0f, 1.0f };
    float modelPosition[3] = { 0.0f, 0.0f, 0.0f };
    float modelRotation[3] = { 0.0f, 0.0f, 0.0f };
    float modelScale[3] = { 1.0f, 1.0f, 1.0f };
    bool animate = false;
    float animTime = 0.f, animSpeed = 1.0f, animRadius = 2.0f;
    bool useNonTrivialSampling = true;

    std::vector<char> readFile(const std::string& path) {
        std::ifstream file(path, std::ios::ate | std::ios::binary);
        if (!file.is_open()) { std::cerr << "Failed to open " << path << "\n"; return {}; }
        size_t size = (size_t)file.tellg();
        std::vector<char> buf(size);
        file.seekg(0); file.read(buf.data(), size);
        return buf;
    }

    VkShaderModule createShaderModule(const std::vector<char>& code) {
        VkShaderModuleCreateInfo ci{}; ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        ci.codeSize = code.size(); ci.pCode = reinterpret_cast<const uint32_t*>(code.data());
        VkShaderModule mod = VK_NULL_HANDLE;
        vkCreateShaderModule(graphics::internal::context.device, &ci, nullptr, &mod);
        return mod;
    }

    void generateSphere(std::vector<Vertex>& vertices, std::vector<uint32_t>& indices, int stacks, int slices) {
        vertices.clear(); indices.clear();
        for (int i = 0; i <= stacks; ++i) {
            float phi = float(M_PI) * float(i) / float(stacks);
            for (int j = 0; j <= slices; ++j) {
                float theta = 2.0f * float(M_PI) * float(j) / float(slices);
                float x = std::sin(phi) * std::cos(theta);
                float y = std::cos(phi);
                float z = std::sin(phi) * std::sin(theta);
                Vertex v;
                v.pos[0] = x; v.pos[1] = y; v.pos[2] = z;
                v.normal[0] = x; v.normal[1] = y; v.normal[2] = z;
                v.uv[0] = float(j) / float(slices);
                v.uv[1] = float(i) / float(stacks);
                vertices.push_back(v);
            }
        }
        for (int i = 0; i < stacks; ++i) {
            for (int j = 0; j < slices; ++j) {
                uint32_t a = i * (slices + 1) + j;
                uint32_t b = a + slices + 1;
                indices.push_back(a);     indices.push_back(b);     indices.push_back(a + 1);
                indices.push_back(a + 1); indices.push_back(b);     indices.push_back(b + 1);
            }
        }
    }

    void copyBuffer(VkBuffer src, VkBuffer dst, VkDeviceSize size) {
        auto& ctx = graphics::internal::context;
        VkCommandPool tempPool;
        VkCommandPoolCreateInfo poolInfo{}; poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT; poolInfo.queueFamilyIndex = ctx.graphics_queue_index;
        vkCreateCommandPool(ctx.device, &poolInfo, nullptr, &tempPool);

        VkCommandBufferAllocateInfo allocInfo{}; allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; allocInfo.commandPool = tempPool; allocInfo.commandBufferCount = 1;
        VkCommandBuffer cmd; vkAllocateCommandBuffers(ctx.device, &allocInfo, &cmd);

        VkCommandBufferBeginInfo beginInfo{}; beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO; beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &beginInfo);
        VkBufferCopy copyRegion{}; copyRegion.size = size;
        vkCmdCopyBuffer(cmd, src, dst, 1, &copyRegion);
        vkEndCommandBuffer(cmd);

        VkSubmitInfo submitInfo{}; submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO; submitInfo.commandBufferCount = 1; submitInfo.pCommandBuffers = &cmd;
        vkQueueSubmit(ctx.graphics_queue, 1, &submitInfo, VK_NULL_HANDLE);
        vkQueueWaitIdle(ctx.graphics_queue);
        vkDestroyCommandPool(ctx.device, tempPool, nullptr);
    }

    void createBufferWithData(VkBuffer& buffer, VmaAllocation& alloc, const void* data, VkDeviceSize size, VkBufferUsageFlags usage) {
        auto& ctx = graphics::internal::context;
        VkBuffer stagingBuffer; VmaAllocation stagingAlloc;
        VkBufferCreateInfo bi{}; bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO; bi.size = size;
        bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VmaAllocationCreateInfo ai{}; ai.usage = VMA_MEMORY_USAGE_AUTO; ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        VmaAllocationInfo info{};
        vmaCreateBuffer(ctx.allocator, &bi, &ai, &stagingBuffer, &stagingAlloc, &info);
        std::memcpy(info.pMappedData, data, (size_t)size);

        bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | usage;
        ai.flags = 0;
        vmaCreateBuffer(ctx.allocator, &bi, &ai, &buffer, &alloc, nullptr);
        copyBuffer(stagingBuffer, buffer, size);
        vmaDestroyBuffer(ctx.allocator, stagingBuffer, stagingAlloc);
    }

    void createTexture(const char* filename) {
        auto& ctx = graphics::internal::context;
        int texWidth, texHeight, texChannels;
        stbi_uc* pixels = stbi_load(filename, &texWidth, &texHeight, &texChannels, STBI_rgb_alpha);
        if (!pixels) { std::cerr << "Failed to load texture " << filename << "\n"; return; }
        VkDeviceSize imageSize = texWidth * texHeight * 4;

        VkBuffer stagingBuffer; VmaAllocation stagingAlloc;
        VkBufferCreateInfo bi{}; bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO; bi.size = imageSize; bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        VmaAllocationCreateInfo ai{}; ai.usage = VMA_MEMORY_USAGE_AUTO; ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        VmaAllocationInfo info{};
        vmaCreateBuffer(ctx.allocator, &bi, &ai, &stagingBuffer, &stagingAlloc, &info);
        std::memcpy(info.pMappedData, pixels, (size_t)imageSize);
        stbi_image_free(pixels);

        VkImageCreateInfo ici{}; ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO; ici.imageType = VK_IMAGE_TYPE_2D;
        ici.extent = { (uint32_t)texWidth, (uint32_t)texHeight, 1 }; ici.mipLevels = 1; ici.arrayLayers = 1;
        ici.format = VK_FORMAT_R8G8B8A8_SRGB; ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        ici.samples = VK_SAMPLE_COUNT_1_BIT; ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VmaAllocationCreateInfo iai{}; iai.usage = VMA_MEMORY_USAGE_AUTO;
        vmaCreateImage(ctx.allocator, &ici, &iai, &textureImage, &textureImageAlloc, nullptr);

        VkCommandPool tempPool;
        VkCommandPoolCreateInfo poolInfo{}; poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO; poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT; poolInfo.queueFamilyIndex = ctx.graphics_queue_index;
        vkCreateCommandPool(ctx.device, &poolInfo, nullptr, &tempPool);
        VkCommandBuffer cmd; VkCommandBufferAllocateInfo cbai{}; cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO; cbai.commandPool = tempPool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
        vkAllocateCommandBuffers(ctx.device, &cbai, &cmd);
        VkCommandBufferBeginInfo cbbi{}; cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO; cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &cbbi);

        VkImageMemoryBarrier barrier{}; barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = textureImage; barrier.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        barrier.srcAccessMask = 0; barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);

        VkBufferImageCopy region{}; region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        region.imageExtent = { (uint32_t)texWidth, (uint32_t)texHeight, 1 };
        vkCmdCopyBufferToImage(cmd, stagingBuffer, textureImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

        barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);

        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{}; si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        vkQueueSubmit(ctx.graphics_queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(ctx.graphics_queue);
        vkDestroyCommandPool(ctx.device, tempPool, nullptr);
        vmaDestroyBuffer(ctx.allocator, stagingBuffer, stagingAlloc);

        VkImageViewCreateInfo ivci{}; ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO; ivci.image = textureImage;
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D; ivci.format = VK_FORMAT_R8G8B8A8_SRGB;
        ivci.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        vkCreateImageView(ctx.device, &ivci, nullptr, &textureImageView);

        VkSamplerCreateInfo sci{}; sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter = VK_FILTER_LINEAR; sci.minFilter = VK_FILTER_LINEAR;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT; sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT; sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sci.anisotropyEnable = VK_FALSE; sci.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK; sci.unnormalizedCoordinates = VK_FALSE;
        sci.compareEnable = VK_FALSE; sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        vkCreateSampler(ctx.device, &sci, nullptr, &textureSampler);

        vkDeviceWaitIdle(ctx.device);
    }


    bool createShadowResources() {
        auto& ctx = graphics::internal::context;
        VkFormatProperties formatProps{};
        vkGetPhysicalDeviceFormatProperties(ctx.physical_device, shadowFormat, &formatProps);
        if ((formatProps.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) == 0 ||
            (formatProps.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) == 0) {
            shadowFormat = VK_FORMAT_D16_UNORM;
            vkGetPhysicalDeviceFormatProperties(ctx.physical_device, shadowFormat, &formatProps);
            if ((formatProps.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) == 0 ||
                (formatProps.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) == 0) {
                std::cerr << "No sampled depth format available for shadow map\n";
                return false;
            }
        }

        VkImageCreateInfo imageInfo{};
        imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        imageInfo.imageType = VK_IMAGE_TYPE_2D;
        imageInfo.format = shadowFormat;
        imageInfo.extent = { shadowExtent.width, shadowExtent.height, 1 };
        imageInfo.mipLevels = 1;
        imageInfo.arrayLayers = 1;
        imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
        imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
        imageInfo.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VmaAllocationCreateInfo allocInfo{};
        allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
        if (vmaCreateImage(ctx.allocator, &imageInfo, &allocInfo, &shadowImage, &shadowImageAlloc, nullptr) != VK_SUCCESS)
            return false;

        VkImageViewCreateInfo viewInfo{};
        viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        viewInfo.image = shadowImage;
        viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format = shadowFormat;
        viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        viewInfo.subresourceRange.baseMipLevel = 0;
        viewInfo.subresourceRange.levelCount = 1;
        viewInfo.subresourceRange.baseArrayLayer = 0;
        viewInfo.subresourceRange.layerCount = 1;
        if (vkCreateImageView(ctx.device, &viewInfo, nullptr, &shadowImageView) != VK_SUCCESS)
            return false;

        VkSamplerCreateInfo samplerInfo{};
        samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        samplerInfo.magFilter = VK_FILTER_LINEAR;
        samplerInfo.minFilter = VK_FILTER_LINEAR;
        samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        samplerInfo.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
        samplerInfo.compareEnable = VK_TRUE;
        samplerInfo.compareOp = VK_COMPARE_OP_LESS;
        samplerInfo.minLod = 0.0f;
        samplerInfo.maxLod = 1.0f;
        if (vkCreateSampler(ctx.device, &samplerInfo, nullptr, &shadowSampler) != VK_SUCCESS)
            return false;
        return true;
    }

    bool createFloorGeometry() {
        const Vertex vertices[] = {
            {{-12.0f, -1.05f, -12.0f}, {0,1,0}, {0,0}},
            {{ 12.0f, -1.05f, -12.0f}, {0,1,0}, {8,0}},
            {{ 12.0f, -1.05f,  12.0f}, {0,1,0}, {8,8}},
            {{-12.0f, -1.05f,  12.0f}, {0,1,0}, {0,8}},
        };
        const uint32_t indices[] = { 0, 2, 1, 0, 3, 2 };
        createBufferWithData(floorVertexBuffer, floorVertexBufferAlloc, vertices, sizeof(vertices), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        createBufferWithData(floorIndexBuffer, floorIndexBufferAlloc, indices, sizeof(indices), VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
        return floorVertexBuffer != VK_NULL_HANDLE && floorIndexBuffer != VK_NULL_HANDLE;
    }

    bool createShadowPipeline() {
        auto& ctx = graphics::internal::context;
        auto code = readFile("shaders/shadow.vert.spv");
        if (code.empty()) return false;
        VkShaderModule module = createShaderModule(code);
        VkPipelineShaderStageCreateInfo stage{};
        stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stage.stage = VK_SHADER_STAGE_VERTEX_BIT;
        stage.module = module;
        stage.pName = "main";

        VkVertexInputBindingDescription binding{};
        binding.binding = 0; binding.stride = sizeof(Vertex); binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
        VkVertexInputAttributeDescription attr{};
        attr.location = 0; attr.binding = 0; attr.format = VK_FORMAT_R32G32B32_SFLOAT; attr.offset = offsetof(Vertex, pos);
        VkPipelineVertexInputStateCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vi.vertexBindingDescriptionCount = 1; vi.pVertexBindingDescriptions = &binding;
        vi.vertexAttributeDescriptionCount = 1; vi.pVertexAttributeDescriptions = &attr;
        VkPipelineInputAssemblyStateCreateInfo ia{};
        ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo vp{};
        vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vp.viewportCount = 1; vp.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo raster{};
        raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        raster.polygonMode = VK_POLYGON_MODE_FILL;
        raster.cullMode = VK_CULL_MODE_NONE;
        raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        raster.depthBiasEnable = VK_TRUE;
        raster.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds{};
        ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.depthTestEnable = VK_TRUE; ds.depthWriteEnable = VK_TRUE; ds.depthCompareOp = VK_COMPARE_OP_LESS;
        VkPipelineColorBlendStateCreateInfo colorBlend{};
        colorBlend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        VkDynamicState dynamicStates[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_DEPTH_BIAS };
        VkPipelineDynamicStateCreateInfo dynamic{};
        dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dynamic.dynamicStateCount = 3; dynamic.pDynamicStates = dynamicStates;

        VkPipelineRenderingCreateInfo rendering{};
        rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        rendering.depthAttachmentFormat = shadowFormat;
        VkGraphicsPipelineCreateInfo gp{};
        gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gp.pNext = &rendering;
        gp.stageCount = 1; gp.pStages = &stage;
        gp.pVertexInputState = &vi; gp.pInputAssemblyState = &ia; gp.pViewportState = &vp;
        gp.pRasterizationState = &raster; gp.pMultisampleState = &ms; gp.pDepthStencilState = &ds;
        gp.pColorBlendState = &colorBlend;
        gp.pDynamicState = &dynamic;
        gp.layout = pipelineLayout;
        gp.renderPass = VK_NULL_HANDLE;
        VkResult result = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gp, nullptr, &shadowPipeline);
        vkDestroyShaderModule(ctx.device, module, nullptr);
        return result == VK_SUCCESS;
    }

    bool createPipeline() {
        auto& ctx = graphics::internal::context;

        VkDescriptorSetLayoutBinding sceneBindings[5]{};
        sceneBindings[0].binding = 0; sceneBindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; sceneBindings[0].descriptorCount = 1; sceneBindings[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
        sceneBindings[1].binding = 1; sceneBindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; sceneBindings[1].descriptorCount = 1; sceneBindings[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        sceneBindings[2].binding = 2; sceneBindings[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; sceneBindings[2].descriptorCount = 1; sceneBindings[2].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        sceneBindings[3].binding = 3; sceneBindings[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; sceneBindings[3].descriptorCount = 1; sceneBindings[3].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        sceneBindings[4].binding = 4; sceneBindings[4].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; sceneBindings[4].descriptorCount = 1; sceneBindings[4].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

        VkDescriptorSetLayoutCreateInfo sceneCI{}; sceneCI.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        sceneCI.bindingCount = 5; sceneCI.pBindings = sceneBindings;
        vkCreateDescriptorSetLayout(ctx.device, &sceneCI, nullptr, &sceneSetLayout);

        VkDescriptorSetLayoutBinding modelBinding{};
        modelBinding.binding = 0; modelBinding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; modelBinding.descriptorCount = 1; modelBinding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

        VkDescriptorSetLayoutCreateInfo modelCI{}; modelCI.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        modelCI.bindingCount = 1; modelCI.pBindings = &modelBinding;
        vkCreateDescriptorSetLayout(ctx.device, &modelCI, nullptr, &modelSetLayout);

        VkDescriptorSetLayout layouts[2] = { sceneSetLayout, modelSetLayout };
        VkPushConstantRange pushRange{}; pushRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT; pushRange.offset = 0; pushRange.size = sizeof(PushConstants);

        VkPipelineLayoutCreateInfo plCI{}; plCI.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plCI.setLayoutCount = 2; plCI.pSetLayouts = layouts;
        plCI.pushConstantRangeCount = 1; plCI.pPushConstantRanges = &pushRange;
        vkCreatePipelineLayout(ctx.device, &plCI, nullptr, &pipelineLayout);

        auto vertCode = readFile("shaders/sphere.vert.spv");
        auto fragCode = readFile("shaders/sphere.frag.spv");
        if (vertCode.empty() || fragCode.empty()) return false;

        VkShaderModule vertMod = createShaderModule(vertCode);
        VkShaderModule fragMod = createShaderModule(fragCode);

        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO; stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT; stages[0].module = vertMod; stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO; stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT; stages[1].module = fragMod; stages[1].pName = "main";

        VkVertexInputBindingDescription binding{}; binding.binding = 0; binding.stride = sizeof(Vertex); binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

        VkVertexInputAttributeDescription attrs[3]{};
        attrs[0].location = 0; attrs[0].binding = 0; attrs[0].format = VK_FORMAT_R32G32B32_SFLOAT; attrs[0].offset = offsetof(Vertex, pos);
        attrs[1].location = 1; attrs[1].binding = 0; attrs[1].format = VK_FORMAT_R32G32B32_SFLOAT; attrs[1].offset = offsetof(Vertex, normal);
        attrs[2].location = 2; attrs[2].binding = 0; attrs[2].format = VK_FORMAT_R32G32_SFLOAT; attrs[2].offset = offsetof(Vertex, uv);

        VkPipelineVertexInputStateCreateInfo viCI{}; viCI.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        viCI.vertexBindingDescriptionCount = 1; viCI.pVertexBindingDescriptions = &binding;
        viCI.vertexAttributeDescriptionCount = 3; viCI.pVertexAttributeDescriptions = attrs;

        VkPipelineInputAssemblyStateCreateInfo iaCI{}; iaCI.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO; iaCI.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo vpCI{}; vpCI.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO; vpCI.viewportCount = 1; vpCI.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo rastCI{}; rastCI.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO; rastCI.polygonMode = VK_POLYGON_MODE_FILL; rastCI.cullMode = VK_CULL_MODE_NONE; rastCI.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE; rastCI.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo msCI{}; msCI.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO; msCI.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo dsCI{}; dsCI.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO; dsCI.depthTestEnable = VK_TRUE; dsCI.depthWriteEnable = VK_TRUE; dsCI.depthCompareOp = VK_COMPARE_OP_LESS;

        VkPipelineColorBlendAttachmentState blendAtt{}; blendAtt.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT; blendAtt.blendEnable = VK_FALSE;
        VkPipelineColorBlendStateCreateInfo cbCI{}; cbCI.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO; cbCI.attachmentCount = 1; cbCI.pAttachments = &blendAtt;

        VkDynamicState dynStates[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
        VkPipelineDynamicStateCreateInfo dynCI{}; dynCI.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO; dynCI.dynamicStateCount = 2; dynCI.pDynamicStates = dynStates;

        VkGraphicsPipelineCreateInfo gpCI{}; gpCI.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpCI.stageCount = 2; gpCI.pStages = stages;
        gpCI.pVertexInputState = &viCI; gpCI.pInputAssemblyState = &iaCI; gpCI.pViewportState = &vpCI;
        gpCI.pRasterizationState = &rastCI; gpCI.pMultisampleState = &msCI; gpCI.pDepthStencilState = &dsCI; gpCI.pColorBlendState = &cbCI; gpCI.pDynamicState = &dynCI;
        gpCI.layout = pipelineLayout; gpCI.renderPass = ctx.render_pass; gpCI.subpass = 0;

        vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gpCI, nullptr, &graphicsPipeline);
        vkDestroyShaderModule(ctx.device, vertMod, nullptr); vkDestroyShaderModule(ctx.device, fragMod, nullptr);
        return graphicsPipeline != VK_NULL_HANDLE;
    }

    bool createDescriptors() {
        auto& ctx = graphics::internal::context;
        VkDescriptorPoolSize poolSizes[3]{};
        poolSizes[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; poolSizes[0].descriptorCount = 3;
        poolSizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; poolSizes[1].descriptorCount = 2;
        poolSizes[2].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; poolSizes[2].descriptorCount = 2;
        VkDescriptorPoolCreateInfo poolCI{}; poolCI.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        poolCI.poolSizeCount = 3; poolCI.pPoolSizes = poolSizes; poolCI.maxSets = 3;
        vkCreateDescriptorPool(ctx.device, &poolCI, nullptr, &descriptorPool);

        VkDescriptorSetAllocateInfo sceneAlloc{}; sceneAlloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        sceneAlloc.descriptorPool = descriptorPool; sceneAlloc.descriptorSetCount = 1; sceneAlloc.pSetLayouts = &sceneSetLayout;
        vkAllocateDescriptorSets(ctx.device, &sceneAlloc, &sceneDescriptorSet);

        VkDescriptorSetAllocateInfo modelAlloc{}; modelAlloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        modelAlloc.descriptorPool = descriptorPool; modelAlloc.descriptorSetCount = 1; modelAlloc.pSetLayouts = &modelSetLayout;
        vkAllocateDescriptorSets(ctx.device, &modelAlloc, &modelDescriptorSet);
        modelAlloc.pSetLayouts = &modelSetLayout;
        vkAllocateDescriptorSets(ctx.device, &modelAlloc, &floorModelDescriptorSet);

        VkDescriptorBufferInfo sceneInfo{ sceneUBO, 0, sizeof(SceneUBO) };
        VkDescriptorBufferInfo pointInfo{ pointLightBuffer, 0, sizeof(PointLight) * MAX_LIGHTS };
        VkDescriptorBufferInfo spotInfo{ spotLightBuffer, 0, sizeof(SpotLight) * MAX_LIGHTS };
        VkDescriptorBufferInfo modelInfo{ modelUBO, 0, sizeof(ModelUBO) };
        VkDescriptorImageInfo imageInfo{ textureSampler, textureImageView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        VkDescriptorImageInfo shadowInfo{ shadowSampler, shadowImageView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };

        VkWriteDescriptorSet writes[7]{};
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; writes[0].dstSet = sceneDescriptorSet; writes[0].dstBinding = 0; writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; writes[0].descriptorCount = 1; writes[0].pBufferInfo = &sceneInfo;
        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; writes[1].dstSet = sceneDescriptorSet; writes[1].dstBinding = 1; writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[1].descriptorCount = 1; writes[1].pBufferInfo = &pointInfo;
        writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; writes[2].dstSet = sceneDescriptorSet; writes[2].dstBinding = 2; writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[2].descriptorCount = 1; writes[2].pBufferInfo = &spotInfo;
        writes[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; writes[3].dstSet = sceneDescriptorSet; writes[3].dstBinding = 3; writes[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; writes[3].descriptorCount = 1; writes[3].pImageInfo = &imageInfo;
        writes[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; writes[4].dstSet = modelDescriptorSet; writes[4].dstBinding = 0; writes[4].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; writes[4].descriptorCount = 1; writes[4].pBufferInfo = &modelInfo;
        writes[5].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; writes[5].dstSet = sceneDescriptorSet; writes[5].dstBinding = 4; writes[5].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; writes[5].descriptorCount = 1; writes[5].pImageInfo = &shadowInfo;
        VkDescriptorBufferInfo floorModelInfo{ floorModelUBO, 0, sizeof(ModelUBO) };
        writes[6].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; writes[6].dstSet = floorModelDescriptorSet; writes[6].dstBinding = 0; writes[6].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; writes[6].descriptorCount = 1; writes[6].pBufferInfo = &floorModelInfo;

        vkUpdateDescriptorSets(ctx.device, 7, writes, 0, nullptr);
        return true;
    }
}

namespace application {

    bool initialize() {
        auto& ctx = graphics::internal::context;

        std::vector<Vertex> vertices; std::vector<uint32_t> indices;
        generateSphere(vertices, indices, 9, 9); indexCount = (uint32_t)indices.size();

        createBufferWithData(vertexBuffer, vertexBufferAlloc, vertices.data(), vertices.size() * sizeof(Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        createBufferWithData(indexBuffer, indexBufferAlloc, indices.data(), indices.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT);

        VkBufferCreateInfo bi{}; bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        VmaAllocationCreateInfo ai{}; ai.usage = VMA_MEMORY_USAGE_AUTO; ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        VmaAllocationInfo info{};

        bi.size = sizeof(SceneUBO); bi.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        vmaCreateBuffer(ctx.allocator, &bi, &ai, &sceneUBO, &sceneUBOAlloc, &info); sceneUBOMapped = (SceneUBO*)info.pMappedData;

        bi.size = sizeof(ModelUBO); bi.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        vmaCreateBuffer(ctx.allocator, &bi, &ai, &modelUBO, &modelUBOAlloc, &info); modelUBOMapped = (ModelUBO*)info.pMappedData;
        vmaCreateBuffer(ctx.allocator, &bi, &ai, &floorModelUBO, &floorModelUBOAlloc, &info);
        floorModelUBOMapped = (ModelUBO*)info.pMappedData;

        bi.size = sizeof(PointLight) * MAX_LIGHTS; bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        vmaCreateBuffer(ctx.allocator, &bi, &ai, &pointLightBuffer, &pointLightAlloc, &info); pointLightMapped = (PointLight*)info.pMappedData;

        bi.size = sizeof(SpotLight) * MAX_LIGHTS; bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        vmaCreateBuffer(ctx.allocator, &bi, &ai, &spotLightBuffer, &spotLightAlloc, &info); spotLightMapped = (SpotLight*)info.pMappedData;

        if (sceneUBOMapped) for (int i = 0; i < sizeof(SceneUBO) / 4; i++) ((int*)sceneUBOMapped)[i] = 0;
        if (modelUBOMapped) for (int i = 0; i < sizeof(ModelUBO) / 4; i++) ((int*)modelUBOMapped)[i] = 0;
        if (floorModelUBOMapped) for (int i = 0; i < sizeof(ModelUBO) / 4; i++) ((int*)floorModelUBOMapped)[i] = 0;
        if (pointLightMapped) for (int i = 0; i < (sizeof(PointLight) * MAX_LIGHTS) / 4; i++) ((int*)pointLightMapped)[i] = 0;
        if (spotLightMapped) for (int i = 0; i < (sizeof(SpotLight) * MAX_LIGHTS) / 4; i++) ((int*)spotLightMapped)[i] = 0;

        pointLightMapped[0].pos[0] = 2.0f; pointLightMapped[0].pos[1] = 2.0f; pointLightMapped[0].pos[2] = 2.0f;
        pointLightMapped[0].color[0] = 1.0f; pointLightMapped[0].color[1] = 0.3f; pointLightMapped[0].color[2] = 0.3f;

        spotLightMapped[0].pos[0] = -2.0f; spotLightMapped[0].pos[1] = 3.0f; spotLightMapped[0].pos[2] = 2.0f;
        spotLightMapped[0].color[0] = 0.3f; spotLightMapped[0].color[1] = 0.3f; spotLightMapped[0].color[2] = 1.0f;
        spotLightMapped[0].dir[0] = 0.0f; spotLightMapped[0].dir[1] = -1.0f; spotLightMapped[0].dir[2] = 0.0f;
        spotLightMapped[0].params[0] = std::cos(15.0f * 3.14159f / 180.0f);
        spotLightMapped[0].params[1] = std::cos(30.0f * 3.14159f / 180.0f);

        createTexture("texture.png");

        if (!createFloorGeometry()) return false;
        if (!createShadowResources()) return false;
        if (!createPipeline()) return false;
        if (!createShadowPipeline()) return false;
        if (!createDescriptors()) return false;
        return true;
    }

    void shutdown() {
        auto& ctx = graphics::internal::context;
        if (ctx.device != VK_NULL_HANDLE) vkDeviceWaitIdle(ctx.device);
        if (textureSampler) vkDestroySampler(ctx.device, textureSampler, nullptr);
        if (shadowSampler) vkDestroySampler(ctx.device, shadowSampler, nullptr);
        if (shadowImageView) vkDestroyImageView(ctx.device, shadowImageView, nullptr);
        if (shadowImage) vmaDestroyImage(ctx.allocator, shadowImage, shadowImageAlloc);
        if (shadowPipeline) vkDestroyPipeline(ctx.device, shadowPipeline, nullptr);
        if (floorVertexBuffer) vmaDestroyBuffer(ctx.allocator, floorVertexBuffer, floorVertexBufferAlloc);
        if (floorIndexBuffer) vmaDestroyBuffer(ctx.allocator, floorIndexBuffer, floorIndexBufferAlloc);
        if (floorModelUBO) vmaDestroyBuffer(ctx.allocator, floorModelUBO, floorModelUBOAlloc);
        if (textureImageView) vkDestroyImageView(ctx.device, textureImageView, nullptr);
        if (textureImage) vmaDestroyImage(ctx.allocator, textureImage, textureImageAlloc);
        if (graphicsPipeline) vkDestroyPipeline(ctx.device, graphicsPipeline, nullptr);
        if (pipelineLayout) vkDestroyPipelineLayout(ctx.device, pipelineLayout, nullptr);
        if (descriptorPool) vkDestroyDescriptorPool(ctx.device, descriptorPool, nullptr);
        if (sceneSetLayout) vkDestroyDescriptorSetLayout(ctx.device, sceneSetLayout, nullptr);
        if (modelSetLayout) vkDestroyDescriptorSetLayout(ctx.device, modelSetLayout, nullptr);
        if (vertexBuffer) vmaDestroyBuffer(ctx.allocator, vertexBuffer, vertexBufferAlloc);
        if (indexBuffer) vmaDestroyBuffer(ctx.allocator, indexBuffer, indexBufferAlloc);
        if (sceneUBO) vmaDestroyBuffer(ctx.allocator, sceneUBO, sceneUBOAlloc);
        if (modelUBO) vmaDestroyBuffer(ctx.allocator, modelUBO, modelUBOAlloc);
        if (pointLightBuffer) vmaDestroyBuffer(ctx.allocator, pointLightBuffer, pointLightAlloc);
        if (spotLightBuffer) vmaDestroyBuffer(ctx.allocator, spotLightBuffer, spotLightAlloc);
    }

    void update(double time) {
        timeAccum += (float)ImGui::GetIO().DeltaTime;
        ImGui::Begin("Scene");
        if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::SliderFloat3("Camera pos", cameraPos, -20.0f, 20.0f);
            ImGui::SliderFloat("FOV", &cameraFov, 10.0f, 120.0f);
        }
        if (ImGui::CollapsingHeader("Ambient", ImGuiTreeNodeFlags_DefaultOpen)) ImGui::ColorEdit3("Ambient color", ambientColor);
        if (ImGui::CollapsingHeader("Directional light", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::SliderFloat3("Dir direction", dirDir, -1.0f, 1.0f);
            ImGui::ColorEdit3("Dir color", dirColor);
        }
        if (ImGui::CollapsingHeader("Shadow mapping", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::SliderFloat("Orthographic area", &shadowOrthoSize, 2.0f, 20.0f, "%.1f");
            ImGui::SliderFloat("Depth bias", &shadowDepthBias, 0.0f, 4.0f, "%.2f");
            ImGui::Text("Shadow map: %u x %u", shadowExtent.width, shadowExtent.height);
        }
        if (ImGui::CollapsingHeader("Point lights", ImGuiTreeNodeFlags_DefaultOpen)) {
            if (ImGui::Button("Add point light") && pointLightCount < (int)MAX_LIGHTS) pointLightCount++;
            ImGui::SameLine();
            if (ImGui::Button("Remove point light") && pointLightCount > 0) pointLightCount--;
            for (int i = 0; i < pointLightCount; ++i) {
                ImGui::PushID(i); ImGui::Text("Point light %d", i);
                ImGui::SliderFloat3("Pos", pointLightMapped[i].pos, -10.0f, 10.0f);
                ImGui::ColorEdit3("Color", pointLightMapped[i].color);
                ImGui::PopID();
            }
        }
        if (ImGui::CollapsingHeader("Spot lights", ImGuiTreeNodeFlags_DefaultOpen)) {
            if (ImGui::Button("Add spot light") && spotLightCount < (int)MAX_LIGHTS) spotLightCount++;
            ImGui::SameLine();
            if (ImGui::Button("Remove spot light") && spotLightCount > 0) spotLightCount--;
            for (int i = 0; i < spotLightCount; ++i) {
                ImGui::PushID(i + 1000); ImGui::Text("Spot light %d", i);
                ImGui::SliderFloat3("Pos", spotLightMapped[i].pos, -10.0f, 10.0f);
                ImGui::ColorEdit3("Color", spotLightMapped[i].color);
                ImGui::SliderFloat3("Dir", spotLightMapped[i].dir, -1.0f, 1.0f);
                float innerDeg = std::acos(spotLightMapped[i].params[0]) * 180.0f / 3.14159f;
                float outerDeg = std::acos(spotLightMapped[i].params[1]) * 180.0f / 3.14159f;
                ImGui::SliderFloat("Inner angle", &innerDeg, 1.0f, 45.0f);
                ImGui::SliderFloat("Outer angle", &outerDeg, 1.0f, 60.0f);
                spotLightMapped[i].params[0] = std::cos(innerDeg * 3.14159f / 180.0f);
                spotLightMapped[i].params[1] = std::cos(outerDeg * 3.14159f / 180.0f);
                ImGui::PopID();
            }
        }
        if (ImGui::CollapsingHeader("Texture Effects", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::Checkbox("Enable Non-trivial Sampling", &useNonTrivialSampling);
        }
        if (ImGui::CollapsingHeader("Material", ImGuiTreeNodeFlags_DefaultOpen)) ImGui::ColorEdit3("Specular color", specularColor);
        if (ImGui::CollapsingHeader("Model", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::SliderFloat3("Model position", modelPosition, -10.0f, 10.0f);
            ImGui::SliderFloat3("Model rotation", modelRotation, -180.0f, 180.0f);
            ImGui::SliderFloat3("Model scale", modelScale, 0.1f, 5.0f);
        }
        if (ImGui::CollapsingHeader("Animation")) {
            ImGui::Checkbox("Animate", &animate);
            ImGui::SliderFloat("Speed", &animSpeed, 0.0f, 5.0f);
            ImGui::SliderFloat("Radius", &animRadius, 0.5f, 5.0f);
        }
        ImGui::End();

        if (animate) animTime += (float)ImGui::GetIO().DeltaTime * animSpeed;
        float px = modelPosition[0], py = modelPosition[1], pz = modelPosition[2];
        if (animate) { px = std::cos(animTime) * animRadius; pz = std::sin(animTime) * animRadius; }

        Mat4 model = Mat4::translation({ px, py, pz })
            * Mat4::rotationY(modelRotation[1] * 3.14159265f / 180.0f)
            * Mat4::rotationX(modelRotation[0] * 3.14159265f / 180.0f)
            * Mat4::rotationZ(modelRotation[2] * 3.14159265f / 180.0f)
            * Mat4::scale({ modelScale[0], modelScale[1], modelScale[2] });

        auto& ctx = graphics::internal::context;
        float aspect = (float)ctx.swapchain_extent.width / (float)ctx.swapchain_extent.height;
        Mat4 view = Mat4::lookAt({ cameraPos[0], cameraPos[1], cameraPos[2] }, { 0.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f });
        Mat4 proj = Mat4::perspective(cameraFov * 3.14159265f / 180.0f, aspect, 0.1f, 100.0f);
        proj.m[5] *= -1.0f;
        Vec3 lightDir{ dirDir[0], dirDir[1], dirDir[2] };
        float lightLen = std::sqrt(lightDir.x*lightDir.x + lightDir.y*lightDir.y + lightDir.z*lightDir.z);
        if (lightLen < 0.001f) lightDir = { -0.5f, -1.0f, -0.5f }, lightLen = std::sqrt(1.5f);
        lightDir.x /= lightLen; lightDir.y /= lightLen; lightDir.z /= lightLen;
        Vec3 lightEye{ -lightDir.x * 10.0f, -lightDir.y * 10.0f, -lightDir.z * 10.0f };
        Vec3 lightUp = std::fabs(lightDir.y) > 0.98f ? Vec3{0,0,1} : Vec3{0,1,0};
        Mat4 lightView = Mat4::lookAt(lightEye, {0,0,0}, lightUp);
        Mat4 lightProj = Mat4::orthographic(-shadowOrthoSize, shadowOrthoSize, -shadowOrthoSize, shadowOrthoSize, 0.1f, 30.0f);
        lightViewProjection = lightProj * lightView;

        if (sceneUBOMapped) {
            sceneUBOMapped->viewProj = proj * view;
            sceneUBOMapped->cameraPos[0] = cameraPos[0]; sceneUBOMapped->cameraPos[1] = cameraPos[1]; sceneUBOMapped->cameraPos[2] = cameraPos[2]; sceneUBOMapped->cameraPos[3] = 1.0f;
            sceneUBOMapped->dirDir[0] = dirDir[0]; sceneUBOMapped->dirDir[1] = dirDir[1]; sceneUBOMapped->dirDir[2] = dirDir[2]; sceneUBOMapped->dirDir[3] = 0.0f;
            sceneUBOMapped->dirColor[0] = dirColor[0]; sceneUBOMapped->dirColor[1] = dirColor[1]; sceneUBOMapped->dirColor[2] = dirColor[2]; sceneUBOMapped->dirColor[3] = 1.0f;
            sceneUBOMapped->ambient[0] = ambientColor[0]; sceneUBOMapped->ambient[1] = ambientColor[1]; sceneUBOMapped->ambient[2] = ambientColor[2]; sceneUBOMapped->ambient[3] = 1.0f;
            sceneUBOMapped->pointCount = pointLightCount;
            sceneUBOMapped->spotCount = spotLightCount;
        }

        if (modelUBOMapped) {
            modelUBOMapped->model = model;
            modelUBOMapped->albedo[0] = 1.0f; modelUBOMapped->albedo[1] = 1.0f; modelUBOMapped->albedo[2] = 1.0f; modelUBOMapped->albedo[3] = 1.0f;
            modelUBOMapped->specular[0] = specularColor[0]; modelUBOMapped->specular[1] = specularColor[1]; modelUBOMapped->specular[2] = specularColor[2]; modelUBOMapped->specular[3] = 1.0f;
        }
        if (floorModelUBOMapped) {
            floorModelUBOMapped->model = Mat4{};
            floorModelUBOMapped->albedo[0] = 0.72f; floorModelUBOMapped->albedo[1] = 0.76f; floorModelUBOMapped->albedo[2] = 0.82f; floorModelUBOMapped->albedo[3] = 1.0f;
            floorModelUBOMapped->specular[0] = 0.15f; floorModelUBOMapped->specular[1] = 0.15f; floorModelUBOMapped->specular[2] = 0.15f; floorModelUBOMapped->specular[3] = 1.0f;
        }
        if (floorModelUBOMapped) {
            floorModelUBOMapped->model = Mat4{};
            floorModelUBOMapped->albedo[0] = 0.72f; floorModelUBOMapped->albedo[1] = 0.76f; floorModelUBOMapped->albedo[2] = 0.82f; floorModelUBOMapped->albedo[3] = 1.0f;
            floorModelUBOMapped->specular[0] = 0.15f; floorModelUBOMapped->specular[1] = 0.15f; floorModelUBOMapped->specular[2] = 0.15f; floorModelUBOMapped->specular[3] = 1.0f;
        }
    }

    void render(const graphics::internal::FrameData& fd) {
        auto& ctx = graphics::internal::context;
        VkCommandBuffer cmd = fd.command_buffer;
        if (graphicsPipeline == VK_NULL_HANDLE || shadowPipeline == VK_NULL_HANDLE) return;

        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo beginCI{}; beginCI.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkBeginCommandBuffer(cmd, &beginCI);

        // Shadow map: transition sampled image to depth attachment.
        VkImageMemoryBarrier toDepth{};
        toDepth.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        toDepth.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
        toDepth.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        toDepth.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        toDepth.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        toDepth.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toDepth.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toDepth.image = shadowImage;
        toDepth.subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
        // First frame starts from UNDEFINED; using UNDEFINED here is valid as previous contents are discarded.
        static bool shadowInitialized = false;
        const bool wasShadowInitialized = shadowInitialized;
        if (!shadowInitialized) {
            toDepth.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            toDepth.srcAccessMask = 0;
            shadowInitialized = true;
        }
        vkCmdPipelineBarrier(cmd,
            wasShadowInitialized ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
            0, 0, nullptr, 0, nullptr, 1, &toDepth);

        VkClearValue depthClear{};
        depthClear.depthStencil = { 1.0f, 0 };
        VkRenderingAttachmentInfo depthAttachment{};
        depthAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        depthAttachment.imageView = shadowImageView;
        depthAttachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        depthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        depthAttachment.clearValue = depthClear;
        VkRenderingInfo shadowRendering{};
        shadowRendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        shadowRendering.renderArea.extent = shadowExtent;
        shadowRendering.layerCount = 1;
        shadowRendering.pDepthAttachment = &depthAttachment;
        vkCmdBeginRendering(cmd, &shadowRendering);

        VkViewport shadowViewport{};
        shadowViewport.width = (float)shadowExtent.width;
        shadowViewport.height = (float)shadowExtent.height;
        shadowViewport.minDepth = 0.0f; shadowViewport.maxDepth = 1.0f;
        VkRect2D shadowScissor{}; shadowScissor.extent = shadowExtent;
        vkCmdSetViewport(cmd, 0, 1, &shadowViewport);
        vkCmdSetScissor(cmd, 0, 1, &shadowScissor);
        vkCmdSetDepthBias(cmd, shadowDepthBias, 0.0f, shadowDepthBias);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowPipeline);
        VkDeviceSize offsets[] = { 0 };
        VkDescriptorSet shadowModelSet = modelDescriptorSet;
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout, 1, 1, &shadowModelSet, 0, nullptr);
        PushConstants pc{};
        pc.lightViewProjection = lightViewProjection;
        pc.modelIndex = 0; pc.time = timeAccum;
        vkCmdPushConstants(cmd, pipelineLayout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushConstants), &pc);
        vkCmdBindVertexBuffers(cmd, 0, 1, &vertexBuffer, offsets);
        vkCmdBindIndexBuffer(cmd, indexBuffer, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cmd, indexCount, 1, 0, 0, 0);

        shadowModelSet = floorModelDescriptorSet;
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout, 1, 1, &shadowModelSet, 0, nullptr);
        vkCmdBindVertexBuffers(cmd, 0, 1, &floorVertexBuffer, offsets);
        vkCmdBindIndexBuffer(cmd, floorIndexBuffer, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cmd, floorIndexCount, 1, 0, 0, 0);
        vkCmdEndRendering(cmd);

        VkImageMemoryBarrier toSample{};
        toSample.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        toSample.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        toSample.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        toSample.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        toSample.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        toSample.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toSample.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toSample.image = shadowImage;
        toSample.subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
        vkCmdPipelineBarrier(cmd,
            VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            0, 0, nullptr, 0, nullptr, 1, &toSample);

        // Main scene pass (the original render pass and pipeline are preserved).
        VkClearValue clearValues[2]{};
        clearValues[0].color = { {0.05f, 0.05f, 0.08f, 1.0f} };
        clearValues[1].depthStencil = { 1.0f, 0 };
        VkRenderPassBeginInfo rpCI{}; rpCI.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rpCI.renderPass = ctx.render_pass; rpCI.framebuffer = fd.framebuffer;
        rpCI.renderArea.extent = ctx.swapchain_extent;
        rpCI.clearValueCount = 2; rpCI.pClearValues = clearValues;
        vkCmdBeginRenderPass(cmd, &rpCI, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, graphicsPipeline);

        VkViewport viewport{};
        viewport.width = (float)ctx.swapchain_extent.width;
        viewport.height = (float)ctx.swapchain_extent.height;
        viewport.maxDepth = 1.0f;
        vkCmdSetViewport(cmd, 0, 1, &viewport);
        VkRect2D scissor{}; scissor.extent = ctx.swapchain_extent;
        vkCmdSetScissor(cmd, 0, 1, &scissor);

        VkDescriptorSet sets[2] = { sceneDescriptorSet, modelDescriptorSet };
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout, 0, 2, sets, 0, nullptr);
        pc.modelIndex = useNonTrivialSampling ? 1 : 0;
        pc.time = timeAccum;
        pc.lightViewProjection = lightViewProjection;
        vkCmdPushConstants(cmd, pipelineLayout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushConstants), &pc);
        vkCmdBindVertexBuffers(cmd, 0, 1, &vertexBuffer, offsets);
        vkCmdBindIndexBuffer(cmd, indexBuffer, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cmd, indexCount, 1, 0, 0, 0);

        sets[1] = floorModelDescriptorSet;
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout, 0, 2, sets, 0, nullptr);
        pc.modelIndex = 0;
        vkCmdPushConstants(cmd, pipelineLayout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushConstants), &pc);
        vkCmdBindVertexBuffers(cmd, 0, 1, &floorVertexBuffer, offsets);
        vkCmdBindIndexBuffer(cmd, floorIndexBuffer, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cmd, floorIndexCount, 1, 0, 0, 0);

        vkCmdEndRenderPass(cmd);
        vkEndCommandBuffer(cmd);
    }
}
