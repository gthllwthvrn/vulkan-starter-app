#include <cstdint>
#include <climits>

#include <iostream>

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <imgui.h>
#include <backends/imgui_impl_glfw.h>

#include "graphics_internal.hpp"
#include "application.hpp"

namespace {

    constexpr int32_t default_window_width = 1280;
    constexpr int32_t default_window_height = 720;

    constexpr char default_window_title[] = "Vulkan Starter App";

    GLFWwindow* glfw_window = nullptr;

} // namespace

int main() {
    int status = EXIT_SUCCESS;

    if (!glfwInit()) {
        std::cerr << "Failed to initialize GLFW\n";
        return EXIT_FAILURE;
    }

    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);

    glfw_window = glfwCreateWindow(default_window_width, default_window_height,
        default_window_title, nullptr, nullptr);
    if (glfw_window == nullptr) {
        std::cerr << "Failed to create GLFW window\n";
        glfwTerminate();
        return EXIT_FAILURE;
    }

    glfwSetFramebufferSizeCallback(glfw_window, [](GLFWwindow*, int width, int height) {
        if (width == 0 || height == 0) return;
        graphics::internal::resize((uint32_t)width, (uint32_t)height);
        });

    if (ImGui::CreateContext() == nullptr) {
        std::cerr << "Failed to create ImGUI context\n";
        glfwDestroyWindow(glfw_window);
        glfwTerminate();
        return EXIT_FAILURE;
    }

    if (!ImGui_ImplGlfw_InitForVulkan(glfw_window, true)) {
        std::cerr << "Failed to initialize ImGUI GLFW backend\n";
        ImGui::DestroyContext();
        glfwDestroyWindow(glfw_window);
        glfwTerminate();
        return EXIT_FAILURE;
    }

    if (!graphics::internal::initialize(glfw_window)) {
        std::cerr << "Failed to initialize graphics\n";
        ImGui_ImplGlfw_Shutdown();
        ImGui::DestroyContext();
        glfwDestroyWindow(glfw_window);
        glfwTerminate();
        return EXIT_FAILURE;
    }

    bool graphics_ok = true;
    bool app_ok = application::initialize();
    if (!app_ok) {
        std::cerr << "[main] application::initialize() failed\n";
    }

    while (app_ok && graphics_ok && !glfwWindowShouldClose(glfw_window)) {
        const double time = glfwGetTime();

        glfwPollEvents();
        ImGui_ImplGlfw_NewFrame();

        ImGui::NewFrame();
        application::update(time);
        ImGui::Render();

        graphics::internal::FrameData fd = graphics::internal::prepare();
        application::render(fd);
        graphics::internal::submitAndPresent();
    }

    std::cerr << "[main] calling application::shutdown()\n";
    application::shutdown();
    std::cerr << "[main] application::shutdown() done\n";

    std::cerr << "[main] calling graphics::internal::shutdown()\n";
    graphics::internal::shutdown();
    std::cerr << "[main] graphics::internal::shutdown() done\n";

    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();

    glfwDestroyWindow(glfw_window);
    glfwTerminate();

    return status;
}