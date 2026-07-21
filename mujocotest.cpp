#include <mujoco/mujoco.h>
#include <GLFW/glfw3.h>
#include <iostream>
#include <string>
#include <cmath>

// ==================== 全局变量（鼠标交互需要跨函数访问）====================
mjvCamera cam;                // 相机
mjModel* m = nullptr;         // 模型
mjData* d = nullptr;          // 数据
GLFWwindow* window = nullptr; // 窗口

// 鼠标状态
bool button_left = false;   // 左键是否按下
bool button_middle = false;   // 中键是否按下
bool button_right = false;   // 右键是否按下
double last_x = 0.0, last_y = 0.0;  // 上一帧鼠标位置

// ==================== 鼠标按钮回调 ====================
void mouse_button_callback(GLFWwindow* /*window*/, int button, int action, int /*mods*/) {
    // 记录按钮按下/释放
    if (button == GLFW_MOUSE_BUTTON_LEFT) {
        button_left = (action == GLFW_PRESS);
    }
    if (button == GLFW_MOUSE_BUTTON_MIDDLE) {
        button_middle = (action == GLFW_PRESS);
    }
    if (button == GLFW_MOUSE_BUTTON_RIGHT) {
        button_right = (action == GLFW_PRESS);
    }
    // 获取当前鼠标位置作为拖动起点
    glfwGetCursorPos(window, &last_x, &last_y);
}

// ==================== 鼠标移动回调（拖动视角） ====================
void cursor_pos_callback(GLFWwindow* /*window*/, double xpos, double ypos) {
    // 防止上一帧坐标未初始化
    if (last_x == 0 && last_y == 0) {
        last_x = xpos;
        last_y = ypos;
        return;
    }

    double dx = xpos - last_x;
    double dy = ypos - last_y;
    last_x = xpos;
    last_y = ypos;

    // 无按钮按下时不处理
    if (!button_left && !button_middle && !button_right) return;

    // 根据按钮调整相机
    if (button_left) {
        // 左键旋转（azimuth 水平角，elevation 俯仰角）
        cam.azimuth += dx * 0.3;
        cam.elevation -= dy * 0.3;
        // 限制俯仰角，避免翻到底部
        if (cam.elevation > 89.0)  cam.elevation = 89.0;
        if (cam.elevation < -89.0) cam.elevation = -89.0;
    }
    else if (button_right) {
        // 右键缩放（距离变化，dy 向上为正，拉远）
        cam.distance *= (1.0 + dy * 0.01);
        if (cam.distance < 0.01) cam.distance = 0.01;
    }
    else if (button_middle) {
        // 中键平移注视点（屏幕坐标映射到世界坐标，这里做简单线性映射）
        // 根据 distance 缩放灵敏度
        double sensitivity = cam.distance * 0.005;
        cam.lookat[0] -= dx * sensitivity;
        cam.lookat[1] += dy * sensitivity;
    }
}

// ==================== 滚轮回调（缩放） ====================
void scroll_callback(GLFWwindow* /*window*/, double /*xoffset*/, double yoffset) {
    cam.distance *= (1.0 - yoffset * 0.1);
    if (cam.distance < 0.01) cam.distance = 0.01;
}

// ==================== 键盘回调（ESC 退出） ====================
void key_callback(GLFWwindow* window, int key, int /*scancode*/, int action, int /*mods*/) {
    if (action == GLFW_PRESS && key == GLFW_KEY_ESCAPE) {
        glfwSetWindowShouldClose(window, GLFW_TRUE);
    }
}

// ==================== 主函数 ====================
int main() {
    // 1. 初始化 GLFW
    if (!glfwInit()) {
        std::cerr << "Failed to init GLFW" << std::endl;
        return 1;
    }

    // 2. 加载模型
    std::string model_path = "C:\\Users\\jack1\\Desktop\\mujoco_xml_model_test.xml";
    char error[1000] = "";
    m = mj_loadXML(model_path.c_str(), nullptr, error, 1000);
    if (!m) {
        std::cerr << "Failed to load model: " << error << std::endl;
        glfwTerminate();
        return 1;
    }
    d = mj_makeData(m);
    std::cout << "Model loaded (nq = " << m->nq << ", nv = " << m->nv << ")" << std::endl;

    // 3. 创建窗口
    window = glfwCreateWindow(1200, 900, "MuJoCo Viewer", nullptr, nullptr);
    if (!window) {
        std::cerr << "Failed to create window" << std::endl;
        mj_deleteData(d);
        mj_deleteModel(m);
        glfwTerminate();
        return 1;
    }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    // 4. 设置输入回调
    glfwSetMouseButtonCallback(window, mouse_button_callback);
    glfwSetCursorPosCallback(window, cursor_pos_callback);
    glfwSetScrollCallback(window, scroll_callback);
    glfwSetKeyCallback(window, key_callback);

    // 5. 渲染上下文
    mjrContext con;
    mjr_defaultContext(&con);
    mjr_makeContext(m, &con, 200);

    // 6. 场景
    mjvScene scene;
    mjv_defaultScene(&scene);
    mjv_makeScene(m, &scene, 2000);

    // 7. 初始化相机（自由视角，手工设置初始位置）
    mjv_defaultCamera(&cam);
    cam.type = mjCAMERA_FREE;
    cam.distance = 5.0;
    cam.azimuth = 90.0;
    cam.elevation = -30.0;
    cam.lookat[0] = 0.0;
    cam.lookat[1] = 0.0;
    cam.lookat[2] = 0.0;

    mjvOption opt;
    mjv_defaultOption(&opt);

    // 8. 主循环
    std::cout << "Entering main loop..." << std::endl;
    while (!glfwWindowShouldClose(window)) {
        int width, height;
        glfwGetFramebufferSize(window, &width, &height);
        mjrRect viewport = { 0, 0, width, height };

        // 背景色
        glClearColor(0.1f, 0.2f, 0.3f, 1.0f);

        // 物理 + 渲染
        mj_step(m, d);
        mjv_updateScene(m, d, &opt, nullptr, &cam, mjCAT_ALL, &scene);
        mjr_render(viewport, &scene, &con);

        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    // 9. 清理
    mjv_freeScene(&scene);
    mjr_freeContext(&con);
    mj_deleteData(d);
    mj_deleteModel(m);
    glfwDestroyWindow(window);
    glfwTerminate();

    return 0;
}