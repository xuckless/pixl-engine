// Written by ../abi.py from ../pixl.abi.json; do not edit.
#include <stdio.h>

#include "../include/pixl.h"

_Static_assert(PIXL_ABI_VERSION == 1, "PIXL_ABI_VERSION == 1");
_Static_assert(PIXL_MAX_PLANES == 4, "PIXL_MAX_PLANES == 4");
_Static_assert(PIXL_MAX_EVENTS == 1024, "PIXL_MAX_EVENTS == 1024");
_Static_assert(sizeof(PixlNamed) == 16, "sizeof(PixlNamed) == 16");
_Static_assert(offsetof(PixlNamed, name) == 0, "offsetof(PixlNamed, name) == 0");
_Static_assert(offsetof(PixlNamed, object) == 8, "offsetof(PixlNamed, object) == 8");
_Static_assert(sizeof(PixlFrameMemory) == 72, "sizeof(PixlFrameMemory) == 72");
_Static_assert(offsetof(PixlFrameMemory, planes) == 0, "offsetof(PixlFrameMemory, planes) == 0");
_Static_assert(offsetof(PixlFrameMemory, strides) == 32, "offsetof(PixlFrameMemory, strides) == 32");
_Static_assert(offsetof(PixlFrameMemory, held) == 64, "offsetof(PixlFrameMemory, held) == 64");
_Static_assert(sizeof(PixlFrameSource) == 48, "sizeof(PixlFrameSource) == 48");
_Static_assert(offsetof(PixlFrameSource, size) == 0, "offsetof(PixlFrameSource, size) == 0");
_Static_assert(offsetof(PixlFrameSource, user) == 8, "offsetof(PixlFrameSource, user) == 8");
_Static_assert(offsetof(PixlFrameSource, frame) == 16, "offsetof(PixlFrameSource, frame) == 16");
_Static_assert(offsetof(PixlFrameSource, done) == 24, "offsetof(PixlFrameSource, done) == 24");
_Static_assert(offsetof(PixlFrameSource, release) == 32, "offsetof(PixlFrameSource, release) == 32");
_Static_assert(offsetof(PixlFrameSource, described) == 40, "offsetof(PixlFrameSource, described) == 40");
_Static_assert(sizeof(PixlVulkanDevice) == 88, "sizeof(PixlVulkanDevice) == 88");
_Static_assert(offsetof(PixlVulkanDevice, size) == 0, "offsetof(PixlVulkanDevice, size) == 0");
_Static_assert(offsetof(PixlVulkanDevice, instance) == 8, "offsetof(PixlVulkanDevice, instance) == 8");
_Static_assert(offsetof(PixlVulkanDevice, api_version) == 16, "offsetof(PixlVulkanDevice, api_version) == 16");
_Static_assert(offsetof(PixlVulkanDevice, physical_device) == 24, "offsetof(PixlVulkanDevice, physical_device) == 24");
_Static_assert(offsetof(PixlVulkanDevice, device) == 32, "offsetof(PixlVulkanDevice, device) == 32");
_Static_assert(offsetof(PixlVulkanDevice, queue) == 40, "offsetof(PixlVulkanDevice, queue) == 40");
_Static_assert(offsetof(PixlVulkanDevice, queue_family) == 48, "offsetof(PixlVulkanDevice, queue_family) == 48");
_Static_assert(offsetof(PixlVulkanDevice, queue_index) == 52, "offsetof(PixlVulkanDevice, queue_index) == 52");
_Static_assert(offsetof(PixlVulkanDevice, instance_extensions) == 56, "offsetof(PixlVulkanDevice, instance_extensions) == 56");
_Static_assert(offsetof(PixlVulkanDevice, instance_extension_count) == 64, "offsetof(PixlVulkanDevice, instance_extension_count) == 64");
_Static_assert(offsetof(PixlVulkanDevice, device_extensions) == 72, "offsetof(PixlVulkanDevice, device_extensions) == 72");
_Static_assert(offsetof(PixlVulkanDevice, device_extension_count) == 80, "offsetof(PixlVulkanDevice, device_extension_count) == 80");
_Static_assert(sizeof(PixlEvent) == 16, "sizeof(PixlEvent) == 16");
_Static_assert(offsetof(PixlEvent, at) == 0, "offsetof(PixlEvent, at) == 0");
_Static_assert(offsetof(PixlEvent, kind) == 4, "offsetof(PixlEvent, kind) == 4");
_Static_assert(offsetof(PixlEvent, value) == 8, "offsetof(PixlEvent, value) == 8");
_Static_assert(offsetof(PixlEvent, channel) == 12, "offsetof(PixlEvent, channel) == 12");
_Static_assert(offsetof(PixlEvent, key) == 13, "offsetof(PixlEvent, key) == 13");
_Static_assert(PixlEventNoteOn == 0, "PixlEventNoteOn == 0");
_Static_assert(PixlEventNoteOff == 1, "PixlEventNoteOff == 1");
_Static_assert(PixlEventBend == 2, "PixlEventBend == 2");
_Static_assert(PixlEventAllOff == 3, "PixlEventAllOff == 3");

// The library's ABI is the header's; its version is printed for run.sh.
int main(void) {
    if (pixl_abi_version() != PIXL_ABI_VERSION)
        return 1;
    puts(pixl_version());
    return 0;
}
