#include "application.hpp"

#include <imgui.h>

#define GLM_FORCE_DEPTH_ZERO_TO_ONE
#define GLM_FORCE_RADIANS

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>

#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>
#include <utility>
#include <cstddef>
#include <functional>
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

namespace application {

    namespace {


        struct Vertex {
            glm::vec3 pos;
            glm::vec2 uv;
            glm::vec3 normal;

            static VkVertexInputBindingDescription bindingDescription() {
                return { 0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX };
            }

            static std::array<VkVertexInputAttributeDescription, 3> attributeDescriptions() {
                return { {
                    { 0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, pos) },
                    { 1, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(Vertex, uv) },
                    { 2, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, normal) },
                } };
            }
        };

        // std140: all fields occupy complete 16-byte slots.
        struct alignas(16) UniformBufferObject {
            glm::mat4 model, view, proj;
            glm::vec4 specular, lightDirection, lightColor, ambient, cameraPosition;
        };
        static_assert(sizeof(UniformBufferObject) == 272);
        VkDeviceSize model_stride = 0;
        constexpr uint32_t model_capacity = 2;
        bool show_second_cube = false; // Optional demonstration of nonzero dynamic offset.
        VkImage texture_image = VK_NULL_HANDLE;
        VmaAllocation texture_allocation = VK_NULL_HANDLE;
        VkImageView texture_view = VK_NULL_HANDLE;
        VkSampler texture_sampler = VK_NULL_HANDLE;

        VkPipelineLayout vk_pipeline_layout = VK_NULL_HANDLE;
        VkPipeline vk_pipeline = VK_NULL_HANDLE;

        VkDescriptorSetLayout vk_descriptor_set_layout = VK_NULL_HANDLE;
        VkDescriptorPool vk_descriptor_pool = VK_NULL_HANDLE;
        VkDescriptorSet vk_descriptor_set = VK_NULL_HANDLE;

        VkBuffer vk_vertex_buffer = VK_NULL_HANDLE;
        VmaAllocation vma_vertex_buffer = VK_NULL_HANDLE;
        uint32_t vertex_count = 0;

        VkBuffer vk_index_buffer = VK_NULL_HANDLE;
        VmaAllocation vma_index_buffer = VK_NULL_HANDLE;
        uint32_t index_count = 0;

        VkBuffer vk_uniform_buffer = VK_NULL_HANDLE;
        VmaAllocation vma_uniform_buffer = VK_NULL_HANDLE;
        void* uniform_buffer_mapped = nullptr;

        // Трансформации куба
        glm::vec3 obj_position(0.0f);
        glm::vec3 obj_rotation(0.0f);
        glm::vec3 obj_scale(1.0f);

        // Camera and lighting controls
        glm::vec3 camera_position(0, 0, 6);
        glm::vec3 camera_rotation(0);
        float camera_fov = 45.0f;
        glm::vec3 specular(1.0f), light_color(1.0f), ambient_color(1.0f);
        glm::vec3 light_direction(-1, -1, -2);
        float shininess = 32.0f, light_intensity = 1.0f, ambient_intensity = 0.15f;

        // ---------- Утилиты ----------
        std::vector<char> readFile(const std::string& path) {
            std::ifstream file(path, std::ios::ate | std::ios::binary);
            if (!file.is_open()) {
                std::cerr << "Failed to open file: " << path << '\n';
                return {};
            }
            size_t size = static_cast<size_t>(file.tellg());
            std::vector<char> buffer(size);
            file.seekg(0);
            file.read(buffer.data(), size);
            return buffer;
        }

        VkShaderModule createShaderModule(const std::vector<char>& code) {
            VkShaderModuleCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            info.codeSize = code.size();
            info.pCode = reinterpret_cast<const uint32_t*>(code.data());
            VkShaderModule module;
            if (vkCreateShaderModule(graphics::internal::context.device, &info, nullptr, &module) != VK_SUCCESS) {
                std::cerr << "Failed to create shader module\n";
                return VK_NULL_HANDLE;
            }
            return module;
        }

        // Four independent vertices per face: flat normals and full [0,1] UVs.
        std::vector<Vertex> generateCube(float size) {
            const float h = size * 0.5f;
            const glm::vec3 corners[] = {
                {-h,-h,h},{h,-h,h},{h,h,h},{-h,h,h},
                {-h,-h,-h},{h,-h,-h},{h,h,-h},{-h,h,-h}
            };
            const uint32_t faces[6][4] = {
                {0,1,2,3},{1,5,6,2},{5,4,7,6},
                {4,0,3,7},{3,2,6,7},{4,5,1,0}
            };
            const glm::vec2 uv[] = {{0,1},{1,1},{1,0},{0,0}};
            std::vector<Vertex> vertices;
            for (const auto& face : faces) {
                const glm::vec3 n = glm::normalize(glm::cross(
                    corners[face[1]]-corners[face[0]], corners[face[2]]-corners[face[0]]));
                for (int i=0; i<4; ++i) vertices.push_back({corners[face[i]],uv[i],n});
            }
            return vertices;
        }
        std::vector<uint32_t> generateCubeIndices() {
            std::vector<uint32_t> indices;
            for (uint32_t i=0; i<24; i+=4)
                indices.insert(indices.end(), {i,i+1,i+2,i+2,i+3,i});
            return indices;
        }

        bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
            VkBuffer& buffer, VmaAllocation& allocation, void** mapped = nullptr) {
            VkBufferCreateInfo bufferInfo{};
            bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bufferInfo.size = size;
            bufferInfo.usage = usage;
            bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

            VmaAllocationCreateInfo allocInfo{};
            allocInfo.usage = mapped ? VMA_MEMORY_USAGE_AUTO : VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
            if (!mapped) allocInfo.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
            if (mapped) {
                allocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                    VMA_ALLOCATION_CREATE_MAPPED_BIT;
            }

            VmaAllocationInfo info{};
            if (vmaCreateBuffer(graphics::internal::context.allocator, &bufferInfo,
                &allocInfo, &buffer, &allocation, &info) != VK_SUCCESS) {
                std::cerr << "Failed to create buffer\n";
                return false;
            }

            if (mapped) {
                *mapped = info.pMappedData;
                if (*mapped == nullptr) {
                    vmaDestroyBuffer(graphics::internal::context.allocator, buffer, allocation);
                    buffer = VK_NULL_HANDLE; allocation = VK_NULL_HANDLE;
                    return false;
                }
            }
            return true;
        }

        // Submit a short transfer command on the graphics queue, then release staging memory.
        bool immediateSubmit(const std::function<void(VkCommandBuffer)>& record) {
            auto& ctx = graphics::internal::context;
            VkCommandPool pool = VK_NULL_HANDLE;
            VkCommandPoolCreateInfo pi{};
            pi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
            pi.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
            pi.queueFamilyIndex = ctx.graphics_queue_index;
            if (vkCreateCommandPool(ctx.device,&pi,nullptr,&pool)!=VK_SUCCESS) return false;
            VkCommandBuffer cmd = VK_NULL_HANDLE;
            VkCommandBufferAllocateInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            ai.commandPool = pool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
            bool ok = vkAllocateCommandBuffers(ctx.device,&ai,&cmd)==VK_SUCCESS;
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            if (ok) ok = vkBeginCommandBuffer(cmd,&bi)==VK_SUCCESS;
            if (ok) { record(cmd); ok = vkEndCommandBuffer(cmd)==VK_SUCCESS; }
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
            if (ok) ok = vkQueueSubmit(ctx.graphics_queue,1,&si,VK_NULL_HANDLE)==VK_SUCCESS;
            if (ok) ok = vkQueueWaitIdle(ctx.graphics_queue)==VK_SUCCESS;
            vkDestroyCommandPool(ctx.device,pool,nullptr);
            return ok;
        }

        bool uploadBuffer(const void* data, VkDeviceSize size, VkBufferUsageFlags usage,
                          VkBuffer& buffer, VmaAllocation& allocation) {
            auto& ctx = graphics::internal::context;
            VkBuffer staging = VK_NULL_HANDLE;
            VmaAllocation memory = VK_NULL_HANDLE;
            void* mapped = nullptr;
            if (!createBuffer(size,VK_BUFFER_USAGE_TRANSFER_SRC_BIT,staging,memory,&mapped)) return false;
            std::memcpy(mapped,data,static_cast<size_t>(size));
            bool ok = vmaFlushAllocation(ctx.allocator,memory,0,VK_WHOLE_SIZE)==VK_SUCCESS;
            if (ok) ok = createBuffer(size,usage|VK_BUFFER_USAGE_TRANSFER_DST_BIT,buffer,allocation);
            if (ok) ok = immediateSubmit([&](VkCommandBuffer cmd) {
                VkBufferCopy copy{0,0,size};
                vkCmdCopyBuffer(cmd,staging,buffer,1,&copy);
                VkBufferMemoryBarrier barrier{};
                barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                barrier.dstAccessMask = (usage & VK_BUFFER_USAGE_INDEX_BUFFER_BIT) ?
                    VK_ACCESS_INDEX_READ_BIT : VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT;
                barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                barrier.buffer = buffer; barrier.offset = 0; barrier.size = size;
                vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                    0,0,nullptr,1,&barrier,0,nullptr);
            });
            vmaDestroyBuffer(ctx.allocator,staging,memory);
            return ok;
        }

        bool createTexture() {
            auto& ctx = graphics::internal::context;
            int width=0,height=0,channels=0;
            stbi_uc* pixels = stbi_load("textures/brick.png",&width,&height,&channels,STBI_rgb_alpha);
            if (!pixels || width<=0 || height<=0) {
                stbi_image_free(pixels);
                std::cerr << "Cannot load textures/brick.png\n";
                return false;
            }
            const VkDeviceSize size = VkDeviceSize(width)*VkDeviceSize(height)*4;
            VkBuffer staging = VK_NULL_HANDLE;
            VmaAllocation memory = VK_NULL_HANDLE;
            void* mapped = nullptr;
            if (!createBuffer(size,VK_BUFFER_USAGE_TRANSFER_SRC_BIT,staging,memory,&mapped)) {
                stbi_image_free(pixels); return false;
            }
            std::memcpy(mapped,pixels,static_cast<size_t>(size));
            stbi_image_free(pixels);
            bool ok = vmaFlushAllocation(ctx.allocator,memory,0,VK_WHOLE_SIZE)==VK_SUCCESS;
            VkImageCreateInfo ii{};
            ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ii.imageType = VK_IMAGE_TYPE_2D; ii.format = VK_FORMAT_R8G8B8A8_SRGB;
            ii.extent = {static_cast<uint32_t>(width),static_cast<uint32_t>(height),1};
            ii.mipLevels = 1; ii.arrayLayers = 1; ii.samples = VK_SAMPLE_COUNT_1_BIT;
            ii.tiling = VK_IMAGE_TILING_OPTIMAL;
            ii.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT|VK_IMAGE_USAGE_SAMPLED_BIT;
            ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE; ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VmaAllocationCreateInfo alloc{};
            alloc.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
            alloc.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
            if (ok) ok = vmaCreateImage(ctx.allocator,&ii,&alloc,&texture_image,&texture_allocation,nullptr)==VK_SUCCESS;
            if (ok) ok = immediateSubmit([&](VkCommandBuffer cmd) {
                VkImageMemoryBarrier b{};
                b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.image = texture_image; b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};
                b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0,0,nullptr,0,nullptr,1,&b);
                VkBufferImageCopy copy{};
                copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT,0,0,1};
                copy.imageExtent = ii.extent;
                vkCmdCopyBufferToImage(cmd,staging,texture_image,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,1,&copy);
                b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                    0,0,nullptr,0,nullptr,1,&b);
            });
            vmaDestroyBuffer(ctx.allocator,staging,memory);
            if (!ok) return false;
            VkImageViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vi.image = texture_image; vi.viewType = VK_IMAGE_VIEW_TYPE_2D; vi.format = ii.format;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};
            if (vkCreateImageView(ctx.device,&vi,nullptr,&texture_view)!=VK_SUCCESS) return false;
            VkSamplerCreateInfo sampler{};
            sampler.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
            sampler.magFilter = sampler.minFilter = VK_FILTER_LINEAR;
            sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
            sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
            sampler.maxLod = 0.0f;
            return vkCreateSampler(ctx.device,&sampler,nullptr,&texture_sampler)==VK_SUCCESS;
        }

        bool createGraphicsPipeline() {
            VkDevice device = graphics::internal::context.device;

            auto vertCode = readFile("shaders/cube.vert.spv");
            auto fragCode = readFile("shaders/cube.frag.spv");
            if (vertCode.empty() || fragCode.empty()) {
                std::cerr << "Shader SPIR-V not found. Compile shaders first with glslc.\n";
                return false;
            }

            VkShaderModule vertModule = createShaderModule(vertCode);
            VkShaderModule fragModule = createShaderModule(fragCode);
            if (!vertModule || !fragModule) {
                if (vertModule) vkDestroyShaderModule(device,vertModule,nullptr);
                if (fragModule) vkDestroyShaderModule(device,fragModule,nullptr);
                return false;
            }

            VkPipelineShaderStageCreateInfo stages[2]{};
            stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
            stages[0].module = vertModule;
            stages[0].pName = "main";
            stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
            stages[1].module = fragModule;
            stages[1].pName = "main";

            auto binding = Vertex::bindingDescription();
            auto attrs = Vertex::attributeDescriptions();
            VkPipelineVertexInputStateCreateInfo vertexInput{};
            vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
            vertexInput.vertexBindingDescriptionCount = 1;
            vertexInput.pVertexBindingDescriptions = &binding;
            vertexInput.vertexAttributeDescriptionCount = static_cast<uint32_t>(attrs.size());
            vertexInput.pVertexAttributeDescriptions = attrs.data();

            VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
            inputAssembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
            inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

            VkPipelineViewportStateCreateInfo viewportState{};
            viewportState.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
            viewportState.viewportCount = 1;
            viewportState.scissorCount = 1;

            VkPipelineRasterizationStateCreateInfo raster{};
            raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
            raster.polygonMode = VK_POLYGON_MODE_FILL;
            raster.cullMode = VK_CULL_MODE_BACK_BIT;
            raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
            raster.lineWidth = 1.0f;

            VkPipelineMultisampleStateCreateInfo multisample{};
            multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
            multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

            VkPipelineDepthStencilStateCreateInfo depthStencil{};
            depthStencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
            depthStencil.depthTestEnable = VK_TRUE;
            depthStencil.depthWriteEnable = VK_TRUE;
            depthStencil.depthCompareOp = VK_COMPARE_OP_LESS;

            VkPipelineColorBlendAttachmentState colorBlendAttachment{};
            colorBlendAttachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
            colorBlendAttachment.blendEnable = VK_FALSE;

            VkPipelineColorBlendStateCreateInfo colorBlend{};
            colorBlend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
            colorBlend.attachmentCount = 1;
            colorBlend.pAttachments = &colorBlendAttachment;

            VkDynamicState dynamicStates[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
            VkPipelineDynamicStateCreateInfo dynamic{};
            dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
            dynamic.dynamicStateCount = 2;
            dynamic.pDynamicStates = dynamicStates;

            VkDescriptorSetLayoutBinding bindings[2]{};
            bindings[0].binding = 0;
            bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
            bindings[0].descriptorCount = 1;
            bindings[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
            bindings[1].binding = 1;
            bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            bindings[1].descriptorCount = 1;
            bindings[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

            VkDescriptorSetLayoutCreateInfo layoutInfo{};
            layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            layoutInfo.bindingCount = 2;
            layoutInfo.pBindings = bindings;
            if (vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &vk_descriptor_set_layout) != VK_SUCCESS) {
                std::cerr << "Failed to create descriptor set layout\n";
                vkDestroyShaderModule(device,vertModule,nullptr);
                vkDestroyShaderModule(device,fragModule,nullptr);
                return false;
            }

            VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
            pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            pipelineLayoutInfo.setLayoutCount = 1;
            pipelineLayoutInfo.pSetLayouts = &vk_descriptor_set_layout;
            if (vkCreatePipelineLayout(device, &pipelineLayoutInfo, nullptr, &vk_pipeline_layout) != VK_SUCCESS) {
                std::cerr << "Failed to create pipeline layout\n";
                vkDestroyShaderModule(device,vertModule,nullptr);
                vkDestroyShaderModule(device,fragModule,nullptr);
                return false;
            }

            VkGraphicsPipelineCreateInfo pipelineInfo{};
            pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
            pipelineInfo.stageCount = 2;
            pipelineInfo.pStages = stages;
            pipelineInfo.pVertexInputState = &vertexInput;
            pipelineInfo.pInputAssemblyState = &inputAssembly;
            pipelineInfo.pViewportState = &viewportState;
            pipelineInfo.pRasterizationState = &raster;
            pipelineInfo.pMultisampleState = &multisample;
            pipelineInfo.pDepthStencilState = &depthStencil;
            pipelineInfo.pColorBlendState = &colorBlend;
            pipelineInfo.pDynamicState = &dynamic;
            pipelineInfo.layout = vk_pipeline_layout;
            pipelineInfo.renderPass = graphics::internal::context.render_pass;
            pipelineInfo.subpass = 0;

            if (vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &vk_pipeline) != VK_SUCCESS) {
                std::cerr << "Failed to create graphics pipeline\n";
                vkDestroyShaderModule(device,vertModule,nullptr);
                vkDestroyShaderModule(device,fragModule,nullptr);
                return false;
            }

            vkDestroyShaderModule(device, vertModule, nullptr);
            vkDestroyShaderModule(device, fragModule, nullptr);
            return true;
        }

        bool createDescriptorSets() {
            VkDevice device = graphics::internal::context.device;

            VkDescriptorPoolSize poolSizes[2] = {
                {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,1},
                {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,1}
            };

            VkDescriptorPoolCreateInfo poolInfo{};
            poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            poolInfo.poolSizeCount = 2;
            poolInfo.pPoolSizes = poolSizes;
            poolInfo.maxSets = 1;
            if (vkCreateDescriptorPool(device, &poolInfo, nullptr, &vk_descriptor_pool) != VK_SUCCESS) {
                std::cerr << "Failed to create descriptor pool\n";
                return false;
            }

            VkDescriptorSetAllocateInfo allocInfo{};
            allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            allocInfo.descriptorPool = vk_descriptor_pool;
            allocInfo.descriptorSetCount = 1;
            allocInfo.pSetLayouts = &vk_descriptor_set_layout;
            if (vkAllocateDescriptorSets(device, &allocInfo, &vk_descriptor_set) != VK_SUCCESS) {
                std::cerr << "Failed to allocate descriptor set\n";
                return false;
            }

            VkDescriptorBufferInfo uboInfo{ vk_uniform_buffer, 0, sizeof(UniformBufferObject) };
            VkDescriptorImageInfo imageInfo{ texture_sampler, texture_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };

            VkWriteDescriptorSet writes[2]{};
            writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[0].dstSet = vk_descriptor_set;
            writes[0].dstBinding = 0;
            writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
            writes[0].descriptorCount = 1;
            writes[0].pBufferInfo = &uboInfo;

            writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[1].dstSet = vk_descriptor_set;
            writes[1].dstBinding = 1;
            writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[1].descriptorCount = 1;
            writes[1].pImageInfo = &imageInfo;

            vkUpdateDescriptorSets(device, 2, writes, 0, nullptr);
            return true;
        }

        void updateUniformBuffer(const glm::vec3& position,
            const glm::vec3& rotation, const glm::vec3& scale, uint32_t model_index = 0) {
            auto& ctx = graphics::internal::context;

            glm::mat4 model(1.0f);
            model = glm::translate(model, position);
            model = glm::rotate(model, glm::radians(rotation.x), glm::vec3(1, 0, 0));
            model = glm::rotate(model, glm::radians(rotation.y), glm::vec3(0, 1, 0));
            model = glm::rotate(model, glm::radians(rotation.z), glm::vec3(0, 0, 1));
            model = glm::scale(model, scale);

            float aspect = 1.0f;
            if (ctx.swapchain_extent.height > 0) {
                aspect = static_cast<float>(ctx.swapchain_extent.width) /
                    static_cast<float>(ctx.swapchain_extent.height);
            }

            glm::mat4 camera = glm::translate(glm::mat4(1), camera_position);
            camera = glm::rotate(camera, glm::radians(camera_rotation.y), glm::vec3(0,1,0));
            camera = glm::rotate(camera, glm::radians(camera_rotation.x), glm::vec3(1,0,0));
            camera = glm::rotate(camera, glm::radians(camera_rotation.z), glm::vec3(0,0,1));
            glm::mat4 view = glm::inverse(camera);
            glm::mat4 proj = glm::perspective(glm::radians(camera_fov), aspect, 0.1f, 100.0f);
            proj[1][1] *= -1.0f; // Vulkan Y-flip

            glm::vec3 direction = glm::length(light_direction) > 0.0001f ? glm::normalize(light_direction) : glm::vec3(0,0,-1);
            UniformBufferObject ubo{ model, view, proj, glm::vec4(specular,shininess),
                glm::vec4(direction,0),glm::vec4(light_color,light_intensity),
                glm::vec4(ambient_color,ambient_intensity),glm::vec4(camera_position,1) };
            auto* destination = static_cast<unsigned char*>(uniform_buffer_mapped) + model_stride*model_index;
            std::memcpy(destination,&ubo,sizeof(ubo));
            vmaFlushAllocation(ctx.allocator,vma_uniform_buffer,model_stride*model_index,sizeof(ubo));
        }

    } // namespace

    bool initialize() {
        auto vertices = generateCube(2.0f);
        auto indices = generateCubeIndices();
        vertex_count = static_cast<uint32_t>(vertices.size());
        index_count = static_cast<uint32_t>(indices.size());
        if (!uploadBuffer(vertices.data(),sizeof(Vertex)*vertex_count,VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                          vk_vertex_buffer,vma_vertex_buffer)) return false;
        if (!uploadBuffer(indices.data(),sizeof(uint32_t)*index_count,VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                          vk_index_buffer,vma_index_buffer)) return false;
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(graphics::internal::context.physical_device,&props);
        const VkDeviceSize alignment = props.limits.minUniformBufferOffsetAlignment;
        model_stride = (sizeof(UniformBufferObject)+alignment-1)/alignment*alignment;
        if (!createBuffer(model_stride*model_capacity,VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                          vk_uniform_buffer,vma_uniform_buffer,&uniform_buffer_mapped)) return false;
        if (!createTexture()) return false;

        if (!createGraphicsPipeline()) return false;
        if (!createDescriptorSets()) return false;

        updateUniformBuffer(obj_position, obj_rotation, obj_scale);

        std::cout << "Cube initialized OK\n";
        return true;
    }

    void shutdown() {
        auto& ctx = graphics::internal::context;
        vkDeviceWaitIdle(ctx.device);

        if (vk_descriptor_pool) vkDestroyDescriptorPool(ctx.device, vk_descriptor_pool, nullptr);
        if (vk_descriptor_set_layout) vkDestroyDescriptorSetLayout(ctx.device, vk_descriptor_set_layout, nullptr);
        if (vk_pipeline) vkDestroyPipeline(ctx.device, vk_pipeline, nullptr);
        if (vk_pipeline_layout) vkDestroyPipelineLayout(ctx.device, vk_pipeline_layout, nullptr);

        if (vk_vertex_buffer) vmaDestroyBuffer(ctx.allocator, vk_vertex_buffer, vma_vertex_buffer);
        if (vk_index_buffer) vmaDestroyBuffer(ctx.allocator, vk_index_buffer, vma_index_buffer);
        if (vk_uniform_buffer) vmaDestroyBuffer(ctx.allocator, vk_uniform_buffer, vma_uniform_buffer);
        if (texture_sampler) vkDestroySampler(ctx.device,texture_sampler,nullptr);
        if (texture_view) vkDestroyImageView(ctx.device,texture_view,nullptr);
        if (texture_image) vmaDestroyImage(ctx.allocator,texture_image,texture_allocation);

        vkQueueWaitIdle(ctx.graphics_queue);
    }

    void update(double /*time*/) {
        ImGui::SetNextWindowPos(ImVec2(12, 12), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize(ImVec2(355, 630), ImGuiCond_FirstUseEver);
        if (ImGui::Begin("Lab 3: Texture Mapping")) {
            if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
                ImGui::PushID("camera");
                ImGui::DragFloat3("Position XYZ", &camera_position.x, 0.05f);
                ImGui::DragFloat3("Rotation XYZ (deg)", &camera_rotation.x, 0.5f);
                ImGui::SliderFloat("FOV (deg)", &camera_fov, 15.0f, 120.0f);
                if (ImGui::Button("Reset camera")) {
                    camera_position = glm::vec3(0, 0, 6);
                    camera_rotation = glm::vec3(0);
                    camera_fov = 45.0f;
                }
                ImGui::PopID();
            }
            if (ImGui::CollapsingHeader("Material", ImGuiTreeNodeFlags_DefaultOpen)) {
                ImGui::TextUnformatted("Albedo: textures/brick.png");
                ImGui::ColorEdit3("Specular color", &specular.x);
                ImGui::SliderFloat("Shininess", &shininess, 1.0f, 256.0f, "%.1f", ImGuiSliderFlags_Logarithmic);
            }
            if (ImGui::CollapsingHeader("Directional Light", ImGuiTreeNodeFlags_DefaultOpen)) {
                ImGui::PushID("directional");
                ImGui::DragFloat3("Ray direction XYZ", &light_direction.x, 0.05f);
                ImGui::ColorEdit3("Color", &light_color.x);
                ImGui::SliderFloat("Intensity", &light_intensity, 0.0f, 3.0f);
                if (ImGui::Button("Reset light")) {
                    light_direction = glm::vec3(-1,-1,-2);
                    light_color = glm::vec3(1);
                    light_intensity = 1.0f;
                }
                ImGui::PopID();
            }
            if (ImGui::CollapsingHeader("Ambient Light", ImGuiTreeNodeFlags_DefaultOpen)) {
                ImGui::PushID("ambient");
                ImGui::ColorEdit3("Color", &ambient_color.x);
                ImGui::SliderFloat("Intensity", &ambient_intensity, 0.0f, 1.0f);
                ImGui::PopID();
            }
            if (ImGui::CollapsingHeader("Object")) {
                ImGui::PushID("object");
                ImGui::Checkbox("Show second cube (UBO demo)", &show_second_cube);
                ImGui::DragFloat3("Position", &obj_position.x, 0.05f);
                ImGui::DragFloat3("Rotation", &obj_rotation.x, 1.0f);
                ImGui::DragFloat3("Scale", &obj_scale.x, 0.05f, 0.1f, 5.0f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
                if (ImGui::Button("Reset object")) {
                    obj_position = glm::vec3(0);
                    obj_rotation = glm::vec3(0);
                    obj_scale = glm::vec3(1);
                }
                ImGui::PopID();
            }
        }
        ImGui::End();
        // Upload only in render(), after prepare() waits for the previous GPU frame.
    }

    void render(const graphics::internal::FrameData& fd) {
        auto& ctx = graphics::internal::context;

        updateUniformBuffer(obj_position, obj_rotation, obj_scale, 0);
        if (show_second_cube)
            updateUniformBuffer(obj_position + glm::vec3(2.8f,0,0), obj_rotation, obj_scale * 0.65f, 1);
        VkCommandBuffer cmd = fd.command_buffer;
        vkResetCommandBuffer(cmd, 0);

        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkBeginCommandBuffer(cmd, &beginInfo);

        VkClearValue clearValues[2]{};
        clearValues[0].color = { { 0.05f, 0.05f, 0.08f, 1.0f } };
        clearValues[1].depthStencil = { 1.0f, 0 };

        VkRenderPassBeginInfo rpBegin{};
        rpBegin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rpBegin.renderPass = ctx.render_pass;
        rpBegin.framebuffer = fd.framebuffer;
        rpBegin.renderArea = { { 0, 0 }, ctx.swapchain_extent };
        rpBegin.clearValueCount = 2;
        rpBegin.pClearValues = clearValues;
        vkCmdBeginRenderPass(cmd, &rpBegin, VK_SUBPASS_CONTENTS_INLINE);

        VkViewport viewport{ 0, 0,
            static_cast<float>(ctx.swapchain_extent.width),
            static_cast<float>(ctx.swapchain_extent.height),
            0.0f, 1.0f };
        vkCmdSetViewport(cmd, 0, 1, &viewport);

        VkRect2D scissor{ { 0, 0 }, ctx.swapchain_extent };
        vkCmdSetScissor(cmd, 0, 1, &scissor);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, vk_pipeline);

        VkBuffer vertexBuffers[] = { vk_vertex_buffer };
        VkDeviceSize offsets[] = { 0 };
        vkCmdBindVertexBuffers(cmd, 0, 1, vertexBuffers, offsets);
        vkCmdBindIndexBuffer(cmd, vk_index_buffer, 0, VK_INDEX_TYPE_UINT32);

        for (uint32_t model_index=0; model_index<(show_second_cube ? model_capacity : 1u); ++model_index) {
            const uint32_t dynamic_offset = static_cast<uint32_t>(model_stride*model_index);
            vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,vk_pipeline_layout,
                0,1,&vk_descriptor_set,1,&dynamic_offset);
            vkCmdDrawIndexed(cmd,index_count,1,0,0,0);
        }

        vkCmdEndRenderPass(cmd);
        vkEndCommandBuffer(cmd);
    }

} // namespace application