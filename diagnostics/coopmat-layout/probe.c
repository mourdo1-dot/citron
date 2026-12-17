// Minimal Vulkan probe: reports the per-lane element layout of a 16x16 f32
// cooperative-matrix accumulator in wave32 on the first AMD GPU.
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define C(x) do{VkResult r_=(x);if(r_){fprintf(stderr,"%s -> %d\n",#x,r_);exit(1);}}while(0)
int main(int argc,char**argv){
    FILE*f=fopen(argc>1?argv[1]:"probe.spv","rb"); if(!f){perror("spv");return 1;}
    fseek(f,0,SEEK_END); long n=ftell(f); rewind(f); uint32_t*code=malloc(n); if(fread(code,1,n,f)!=(size_t)n){perror("read");return 1;} fclose(f);
    VkApplicationInfo ai={.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO,.apiVersion=VK_API_VERSION_1_3};
    VkInstanceCreateInfo ici={.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,.pApplicationInfo=&ai};
    VkInstance inst; C(vkCreateInstance(&ici,0,&inst));
    uint32_t cnt=8; VkPhysicalDevice devs[8]; C(vkEnumeratePhysicalDevices(inst,&cnt,devs));
    VkPhysicalDevice gpu=0; VkPhysicalDeviceProperties pr;
    for(uint32_t i=0;i<cnt;i++){vkGetPhysicalDeviceProperties(devs[i],&pr); if(pr.vendorID==0x1002&&pr.deviceType==VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU){gpu=devs[i];break;}}
    if(!gpu){fprintf(stderr,"no AMD GPU\n");return 1;}
    printf("device: %s\n",pr.deviceName);
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,.cooperativeMatrix=1};
    VkPhysicalDeviceVulkan13Features v13={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,.subgroupSizeControl=1,.pNext=&cm};
    VkPhysicalDeviceVulkan11Features v11={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,.storageBuffer16BitAccess=1,.pNext=&v13};
    VkPhysicalDeviceVulkan12Features v12={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,.shaderFloat16=1,.vulkanMemoryModel=1,.pNext=&v11};
    const char*ext[]={"VK_KHR_cooperative_matrix"}; float prio=1;
    VkDeviceQueueCreateInfo qci={.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,.queueCount=1,.pQueuePriorities=&prio};
    VkDeviceCreateInfo dci={.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,.pNext=&v12,.queueCreateInfoCount=1,.pQueueCreateInfos=&qci,.enabledExtensionCount=1,.ppEnabledExtensionNames=ext};
    VkDevice dev; C(vkCreateDevice(gpu,&dci,0,&dev)); VkQueue q; vkGetDeviceQueue(dev,0,0,&q);
    uint32_t bytes=2816*4;
    VkBufferCreateInfo bci={.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,.size=bytes,.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT};
    VkBuffer buf; C(vkCreateBuffer(dev,&bci,0,&buf)); VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev,buf,&mr);
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(gpu,&mp); uint32_t t=0;
    for(;t<mp.memoryTypeCount;t++) if((mr.memoryTypeBits&(1u<<t))&&(mp.memoryTypes[t].propertyFlags&6)==6) break;
    VkMemoryAllocateInfo mai={.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,.allocationSize=mr.size,.memoryTypeIndex=t};
    VkDeviceMemory mem; C(vkAllocateMemory(dev,&mai,0,&mem)); C(vkBindBufferMemory(dev,buf,mem,0));
    float*p; C(vkMapMemory(dev,mem,0,bytes,0,(void**)&p)); for(int i=0;i<256;i++)p[i]=i; for(int i=256;i<2560;i++)p[i]=-1; for(int i=0;i<256;i++)((int32_t*)p)[2560+i]=i;
    { _Float16*hp=(_Float16*)p; for(int i=0;i<256;i++) hp[512+i]=(_Float16)i; }
    VkDescriptorSetLayoutBinding b={0,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT};
    VkDescriptorSetLayoutCreateInfo dl={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,.bindingCount=1,.pBindings=&b};
    VkDescriptorSetLayout dsl; C(vkCreateDescriptorSetLayout(dev,&dl,0,&dsl));
    VkPipelineLayoutCreateInfo pl={.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,.setLayoutCount=1,.pSetLayouts=&dsl};
    VkPipelineLayout lay; C(vkCreatePipelineLayout(dev,&pl,0,&lay));
    VkShaderModuleCreateInfo sm={.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,.codeSize=n,.pCode=code};
    VkShaderModule mod; C(vkCreateShaderModule(dev,&sm,0,&mod));
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo w32={.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,.requiredSubgroupSize=32};
    VkComputePipelineCreateInfo cp={.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,.layout=lay,
        .stage={.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,.pNext=&w32,.stage=VK_SHADER_STAGE_COMPUTE_BIT,.module=mod,.pName="main"}};
    VkPipeline pipe; C(vkCreateComputePipelines(dev,0,1,&cp,0,&pipe));
    VkDescriptorPoolSize ps={VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1};
    VkDescriptorPoolCreateInfo dp={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,.maxSets=1,.poolSizeCount=1,.pPoolSizes=&ps};
    VkDescriptorPool pool; C(vkCreateDescriptorPool(dev,&dp,0,&pool));
    VkDescriptorSetAllocateInfo da={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,.descriptorPool=pool,.descriptorSetCount=1,.pSetLayouts=&dsl};
    VkDescriptorSet ds; C(vkAllocateDescriptorSets(dev,&da,&ds));
    VkDescriptorBufferInfo bi={buf,0,bytes};
    VkWriteDescriptorSet wd={.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,.dstSet=ds,.descriptorCount=1,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.pBufferInfo=&bi};
    vkUpdateDescriptorSets(dev,1,&wd,0,0);
    VkCommandPoolCreateInfo cpi={.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    VkCommandPool cpool; C(vkCreateCommandPool(dev,&cpi,0,&cpool));
    VkCommandBufferAllocateInfo ca={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,.commandPool=cpool,.commandBufferCount=1};
    VkCommandBuffer cb; C(vkAllocateCommandBuffers(dev,&ca,&cb));
    VkCommandBufferBeginInfo cbi={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    C(vkBeginCommandBuffer(cb,&cbi)); vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pipe);
    vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,lay,0,1,&ds,0,0); vkCmdDispatch(cb,1,1,1); C(vkEndCommandBuffer(cb));
    VkSubmitInfo si={.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO,.commandBufferCount=1,.pCommandBuffers=&cb};
    C(vkQueueSubmit(q,1,&si,0)); C(vkQueueWaitIdle(q));
    // Each lane element is decoded as (row,col) of the source matrix; the
    // layout rules of shaders/wmma_layout.glsl are then checked against it.
    const char*names[4]={"A float16","B float16","accumulator float32","accumulator int32"};
    int offs[4]={3,19,35,44}, lens[4];
    for(int m=0;m<4;m++) lens[m]=(int)p[512+(m<3?m:43)];
    int verbose=getenv("PROBE_VERBOSE")!=NULL, ok11[4]={1,1,1,1}, ok12[4]={1,1,1,1};
    for(int m=0;m<4;m++){
        if(verbose) printf("\n%s: %d elements per lane\n",names[m],lens[m]);
        for(int l=0;l<32;l++){ float*o=p+512+l*59+offs[m]; if(verbose) printf("lane %2d:",l);
            for(int e=0;e<lens[m];e++){ int v=(int)o[e], r=v/16, c=v%16; if(verbose) printf(" %d,%d",r,c);
                /* A: row = lane%16, k = col. B and accumulators: col = lane%16, k/row = r. */
                int major=m==0?r:c, k=m==0?c:r;
                if(major!=l%16) ok11[m]=ok12[m]=0;
                int want11 = m<2 ? e : 2*e+l/16, want12 = e+8*(l/16);
                if(m<2 && lens[m]!=16) ok11[m]=0;
                if(lens[m]!=8) ok12[m]=0;
                if(k!=want11) ok11[m]=0;
                if(k!=want12) ok12[m]=0; }
            if(verbose) printf("\n"); }
    }
    int all11=1, all12=1;
    printf("%-22s %8s  %-6s %-6s\n","fragment","elements","gfx11","gfx12");
    for(int m=0;m<4;m++){ printf("%-22s %8d  %-6s %-6s\n",names[m],lens[m],ok11[m]?"match":"-",ok12[m]?"match":"-"); all11&=ok11[m]; all12&=ok12[m]; }
    printf("layout: %s\n", all12?"gfx12 (RDNA4)": all11?"gfx11 (RDNA3)":"UNKNOWN - set PROBE_VERBOSE=1 and report it");
    return all11||all12 ? 0 : 2;

}
