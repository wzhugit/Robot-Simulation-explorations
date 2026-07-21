/*
#include <iostream>
#include <vector>
#include <mujoco/mujoco.h>
#include <GLFW/glfw3.h>
#include <opencv2/opencv.hpp>

int main() {
    // ===== 1. 初始化 GLFW =====
    if (!glfwInit()) {
        std::cerr << "Failed to init GLFW" << std::endl;
        return 1;
    }

    // ===== 2. 模型 XML =====
    std::string xml = R"(
    <mujoco>
        <asset>
            <texture name="grid" type="2d" builtin="checker" width="512" height="512"
                rgb1=".1 .2 .3" rgb2=".9 .8 .7"/>
            <material name="grid_mat" texture="grid" texrepeat="2 2"/>
        </asset>
        <worldbody>
            <geom name="floor" type="plane" size="5 5 0.1" material="grid_mat"/>
            <geom name="box" type="box" size=".25 .25 .25" pos="0 0 0.25" rgba=".8 .2 .2 1"/>
            <camera name="cam1" mode="fixed" pos="0 -3 1.5" xyaxes="1 0 0 0 0.447 0.894"/>
        </worldbody>
    </mujoco>)";

    char error[1000] = "";
    mjModel* model = mj_loadXML(xml.c_str(), nullptr, error, 1000);
    if (!model) {
        std::cerr << "Load model error: " << error << std::endl;
        glfwTerminate();
        return -1;
    }
    mjData* data = mj_makeData(model);

    // ===== 3. 创建 GLFW 窗口 =====
    GLFWwindow* window = glfwCreateWindow(800, 600, "MuJoCo Window", nullptr, nullptr);
    if (!window) {
        std::cerr << "Failed to create GLFW window" << std::endl;
        mj_deleteData(data);
        mj_deleteModel(model);
        glfwTerminate();
        return 1;
    }
    glfwMakeContextCurrent(window);   // 当前线程的 OpenGL 上下文

    // ===== 4. 初始化 MuJoCo 渲染 =====
    mjrContext rcontext;
    mjr_defaultContext(&rcontext);
    mjr_makeContext(model, &rcontext, mjFONTSCALE_150);

    // ===== 5. 相机设置 =====
    mjvCamera cam;
    mjv_defaultCamera(&cam);
    int cam_id = mj_name2id(model, mjOBJ_CAMERA, "cam1");
    if (cam_id >= 0) {
        cam.type = mjCAMERA_FIXED;
        cam.fixedcamid = cam_id;
    }
    else {
        cam.type = mjCAMERA_FREE;
        cam.lookat[0] = 0; cam.lookat[1] = 0; cam.lookat[2] = 0.25;
        cam.distance = 3;
        cam.azimuth = 90;
        cam.elevation = -20;
    }

    mjvOption opt;
    mjv_defaultOption(&opt);
    mjvScene scene;
    mjv_defaultScene(&scene);
    mjv_makeScene(model, &scene, 2000);

    // ===== 6. 创建 OpenCV 窗口（在 GL 上下文激活后） =====
    cv::startWindowThread();
    cv::namedWindow("MuJoCo Camera", cv::WINDOW_NORMAL | cv::WINDOW_KEEPRATIO);
    cv::moveWindow("MuJoCo Camera", 900, 50);
    // 提示：不要在 OpenCV 窗口中使用 OpenGL 后端

    std::cout << "Entering main loop..." << std::endl;

    // ===== 7. 主循环 =====
    while (!glfwWindowShouldClose(window)) {
        mj_step(model, data);

        mjv_updateScene(model, data, &opt, nullptr, &cam, mjCAT_ALL, &scene);

        int width, height;
        glfwGetFramebufferSize(window, &width, &height);
        mjrRect viewport = { 0, 0, width, height };

        // 渲染到窗口后台缓冲区
        mjr_setBuffer(mjFB_WINDOW, &rcontext);
        mjr_render(viewport, &scene, &rcontext);

        // 读取像素（RGB 顺序）
        std::vector<unsigned char> rgb(width * height * 3);
        std::vector<float> depth(width * height);
        mjr_readPixels(rgb.data(), depth.data(), viewport, &rcontext);

        // 用 OpenCV 显示（必须在 swap 之前读取，因为交换后内容被清除）
        cv::Mat img(height, width, CV_8UC3, rgb.data());
        cv::cvtColor(img, img, cv::COLOR_RGB2BGR);
        cv::imshow("MuJoCo Camera", img);

        // 交换 GLFW 缓冲区，使渲染结果可见
        glfwSwapBuffers(window);
        glfwPollEvents();

        // 关键：waitKey 必须在交换后调用，给 OpenCV 足够时间刷新窗口
        int key = cv::waitKey(1);
        if (key == 27) break;   // ESC 退出
    }

    // ===== 8. 清理 =====
    mjv_freeScene(&scene);
    mjr_freeContext(&rcontext);
    mj_deleteData(data);
    mj_deleteModel(model);
    glfwDestroyWindow(window);
    glfwTerminate();

    return 0;
}
*/

#include <iostream>
#include <vector>
#include <mujoco/mujoco.h>
#include <GLFW/glfw3.h>
#include <opencv2/opencv.hpp>


int main()
{
    cv::Mat img = cv::imread("F:\\20220219102409.jpg");

    cv::Mat histquailized;

    cv::Mat gray;

    cv::cvtColor(img, gray, cv::COLOR_RGB2GRAY);

    cv::namedWindow("Gray", cv::WINDOW_AUTOSIZE);
    cv::imshow("Gray", gray);
    cv::waitKey(0);
    cv::destroyWindow("Gray");

    cv::equalizeHist(gray, histquailized);

    cv::namedWindow("Hist Equalized", cv::WINDOW_AUTOSIZE);
    cv::imshow("Hist Equalized", gray);
    cv::waitKey(0);
    cv::destroyWindow("Hist Equalized");

    if (img.empty())
    {
        return -1;
    }

    cv::namedWindow("Example 1", cv::WINDOW_AUTOSIZE);
    cv::imshow("Example 1", img);
    cv::waitKey(0);
    cv::destroyWindow("Example 1");

    cv::Mat edge;
    cv::Canny(img, edge, 20, 250);
    cv::imshow("Edge by Canny", edge);
    cv::waitKey(0);
    cv::destroyWindow("Edge by Canny");

    return 0;

}