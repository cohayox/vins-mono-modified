#include <stdio.h>
#include <queue>
#include <map>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <ros/ros.h>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>

#include "estimator.h"
#include "parameters.h"
#include "utility/visualization.h"
#include <sensor_msgs/image_encodings.h>
#include "nav_msgs/Path.h"
#include <signal.h>

Estimator estimator;

std::condition_variable con;
double current_time = -1;
queue<sensor_msgs::ImuConstPtr> imu_buf;
queue<sensor_msgs::PointCloudConstPtr> feature_buf;
queue<sensor_msgs::PointCloudConstPtr> relo_buf;
int sum_of_wait = 0;

std::mutex m_buf;
std::mutex m_state;
std::mutex i_buf;
std::mutex m_estimator;

double latest_time;
Eigen::Vector3d tmp_P;
Eigen::Quaterniond tmp_Q;
Eigen::Vector3d tmp_V;
Eigen::Vector3d tmp_Ba;
Eigen::Vector3d tmp_Bg;
Eigen::Vector3d acc_0;
Eigen::Vector3d gyr_0;
bool init_feature = 0;
bool init_imu = 1;
double last_imu_t = 0;
cv_bridge::CvImagePtr cv_ptr;  // 缓存原始图像
std::mutex m_image;  // 图像缓存的互斥锁
ros::Publisher img_pub; 

struct TrackingStats {
    int total_frames = 0;               // 总帧数
    int lost_frames = 0;                // 丢失帧数
    int loop_closures = 0;              // 回环闭合次数
    unsigned int last_loop_seq = -1;              // 上一次回环ID（避免重复计数）
    std::vector<int> feature_counts;    // 每帧特征点数量
    double last_fps_time = 0.0;  // 上一次计算帧率的时间
    int frames_since_last_check = 0;  // 上次计算后累计的帧数
    double current_fps = 0.0;  // 当前帧率
    double imu_input_time = 0.0;  // 接收IMU数据的时间戳
    double frame_process_start = 0.0;  // 开始处理图像帧的时间
    std::vector<double> frame_durations;  // 每帧的处理耗时（秒）
    double total_process_time = 0.0;  // 总处理时间
    double initial_time = 0.0;
} stats;

void predict(const sensor_msgs::ImuConstPtr &imu_msg)
{
    double t = imu_msg->header.stamp.toSec();
    if (init_imu)
    {
        latest_time = t;
        init_imu = 0;
        return;
    }
    double dt = t - latest_time;
    latest_time = t;

    double dx = imu_msg->linear_acceleration.x;
    double dy = imu_msg->linear_acceleration.y;
    double dz = imu_msg->linear_acceleration.z;
    Eigen::Vector3d linear_acceleration{dx, dy, dz};

    double rx = imu_msg->angular_velocity.x;
    double ry = imu_msg->angular_velocity.y;
    double rz = imu_msg->angular_velocity.z;
    Eigen::Vector3d angular_velocity{rx, ry, rz};

    Eigen::Vector3d un_acc_0 = tmp_Q * (acc_0 - tmp_Ba) - estimator.g;

    Eigen::Vector3d un_gyr = 0.5 * (gyr_0 + angular_velocity) - tmp_Bg;
    tmp_Q = tmp_Q * Utility::deltaQ(un_gyr * dt);

    Eigen::Vector3d un_acc_1 = tmp_Q * (linear_acceleration - tmp_Ba) - estimator.g;

    Eigen::Vector3d un_acc = 0.5 * (un_acc_0 + un_acc_1);

    tmp_P = tmp_P + dt * tmp_V + 0.5 * dt * dt * un_acc;
    tmp_V = tmp_V + dt * un_acc;

    acc_0 = linear_acceleration;
    gyr_0 = angular_velocity;
}

void loop_callback(const nav_msgs::PathConstPtr& loop_msg);

void update()
{
    TicToc t_predict;
    latest_time = current_time;
    tmp_P = estimator.Ps[WINDOW_SIZE];
    tmp_Q = estimator.Rs[WINDOW_SIZE];
    tmp_V = estimator.Vs[WINDOW_SIZE];
    tmp_Ba = estimator.Bas[WINDOW_SIZE];
    tmp_Bg = estimator.Bgs[WINDOW_SIZE];
    acc_0 = estimator.acc_0;
    gyr_0 = estimator.gyr_0;

    queue<sensor_msgs::ImuConstPtr> tmp_imu_buf = imu_buf;
    for (sensor_msgs::ImuConstPtr tmp_imu_msg; !tmp_imu_buf.empty(); tmp_imu_buf.pop())
        predict(tmp_imu_buf.front());

}

std::vector<std::pair<std::vector<sensor_msgs::ImuConstPtr>, sensor_msgs::PointCloudConstPtr>>
getMeasurements()
{
    std::vector<std::pair<std::vector<sensor_msgs::ImuConstPtr>, sensor_msgs::PointCloudConstPtr>> measurements;

    while (true)
    {
        if (imu_buf.empty() || feature_buf.empty())
            return measurements;

        if (!(imu_buf.back()->header.stamp.toSec() > feature_buf.front()->header.stamp.toSec() + estimator.td))
        {
            //ROS_WARN("wait for imu, only should happen at the beginning");
            sum_of_wait++;
            return measurements;
        }

        if (!(imu_buf.front()->header.stamp.toSec() < feature_buf.front()->header.stamp.toSec() + estimator.td))
        {
            ROS_WARN("throw img, only should happen at the beginning");
            feature_buf.pop();
            continue;
        }
        sensor_msgs::PointCloudConstPtr img_msg = feature_buf.front();
        feature_buf.pop();

        std::vector<sensor_msgs::ImuConstPtr> IMUs;
        while (imu_buf.front()->header.stamp.toSec() < img_msg->header.stamp.toSec() + estimator.td)
        {
            IMUs.emplace_back(imu_buf.front());
            imu_buf.pop();
        }
        IMUs.emplace_back(imu_buf.front());
        if (IMUs.empty())
            ROS_WARN("no imu between two image");
        measurements.emplace_back(IMUs, img_msg);
    }
    return measurements;
}

void imu_callback(const sensor_msgs::ImuConstPtr &imu_msg)
{
    stats.imu_input_time = ros::Time::now().toSec();
    if (imu_msg->header.stamp.toSec() <= last_imu_t)
    {
        ROS_WARN("imu message in disorder!");
        return;
    }
    last_imu_t = imu_msg->header.stamp.toSec();

    m_buf.lock();
    imu_buf.push(imu_msg);
    m_buf.unlock();
    con.notify_one();

    last_imu_t = imu_msg->header.stamp.toSec();

    {
        std::lock_guard<std::mutex> lg(m_state);
        predict(imu_msg);
        std_msgs::Header header = imu_msg->header;
        header.frame_id = "world";
        if (estimator.solver_flag == Estimator::SolverFlag::NON_LINEAR)
            pubLatestOdometry(tmp_P, tmp_Q, tmp_V, header);
    }
}


void feature_callback(const sensor_msgs::PointCloudConstPtr &feature_msg)
{
    if (!init_feature)
    {
        //skip the first detected feature, which doesn't contain optical flow speed
        init_feature = 1;
        return;
    }
    m_buf.lock();
    feature_buf.push(feature_msg);
    m_buf.unlock();
    con.notify_one();
}

void image_callback(const sensor_msgs::ImageConstPtr& img_msg) {
    stats.frame_process_start = ros::Time::now().toSec();
    std::lock_guard<std::mutex> lg(m_image);
    try {
        cv_ptr = cv_bridge::toCvCopy(img_msg ,sensor_msgs::image_encodings::MONO8);
        // 新增：打印日志，确认收到图像
        ROS_INFO("receive successedaaaaaaaaaaaaaaaaaaaaaaa: %.3f,size: %dx%d", 
                 img_msg->header.stamp.toSec(), 
                 cv_ptr->image.cols, cv_ptr->image.rows);
    } catch (cv_bridge::Exception& e) {
        ROS_ERROR("eeeeeeeeeeeeeeeeeee %s", e.what());
        return;
    }
}


// 回环回调函数（使用正确的消息类型）
void loop_callback(const nav_msgs::PathConstPtr& loop_msg) {
    // 通过消息序列号判断新回环（去重）
    if (loop_msg->header.seq > stats.last_loop_seq) {
        stats.loop_closures++;
        stats.last_loop_seq = loop_msg->header.seq;
        ROS_INFO("new loop. loop count : %d, loop seq: (%d)", 
                 stats.loop_closures, loop_msg->header.seq);
    }
}

void restart_callback(const std_msgs::BoolConstPtr &restart_msg)
{
    if (restart_msg->data == true)
    {
        ROS_WARN("restart the estimator!");
        m_buf.lock();
        while(!feature_buf.empty())
            feature_buf.pop();
        while(!imu_buf.empty())
            imu_buf.pop();
        m_buf.unlock();
        m_estimator.lock();
        estimator.clearState();
        estimator.setParameter();
        m_estimator.unlock();
        current_time = -1;
        last_imu_t = 0;
    }
    return;
}

void relocalization_callback(const sensor_msgs::PointCloudConstPtr &points_msg)
{
    //printf("relocalization callback! \n");
    m_buf.lock();
    relo_buf.push(points_msg);
    m_buf.unlock();
}

// 函数实现（添加欧拉角参数和绘制逻辑）
cv::Mat draw_features_and_pose(const cv::Mat& img, 
                             const std::vector<cv::Point2f>& keypoints,
                             const Eigen::Vector3d& pose,
                             double roll, double pitch, double yaw) {  // 新增参数
    
    cv::Mat img_copy = img.clone();
    
    // 1. 绘制特征点（保持不变）
    for (const auto& pt : keypoints) {
        cv::circle(img_copy, pt, 2, cv::Scalar(0, 0, 255), -1);  // 红色圆点标记特征点
    }
    
    // 2. 绘制位置坐标（保持不变）
    std::string pos_text = cv::format("Pos: (%.2f, %.2f, %.2f)", 
                                     pose.x(), pose.y(), pose.z());
    cv::putText(img_copy, pos_text, cv::Point(10, 30), 
               cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);  // 绿色文字
    
    // 3. 新增：绘制欧拉角
    std::string euler_text = cv::format("Euler: R=%.1f*, P=%.1f*, Y=%.1f*", 
                                       roll, pitch, yaw);
    cv::putText(img_copy, euler_text, cv::Point(10, 60),  // 位置在坐标下方
               cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);  // 蓝色文字
    
    return img_copy;
}

void print_stats(int sig) {
    ROS_INFO("\n=====  tracking results count =====");
    ROS_INFO("Total frame: %d", stats.total_frames);
    ROS_INFO("lose frame: %d", stats.lost_frames);
    ROS_INFO("successful rate: %.2f%%", 
             (1 - (float)stats.lost_frames / stats.total_frames) * 100);
    
    ROS_INFO("\n===== feature points count =====");
    if (!stats.feature_counts.empty()) {
        int total_features = accumulate(stats.feature_counts.begin(), 
                                       stats.feature_counts.end(), 0);
        ROS_INFO(" averange keypoint per frame: %.1f", 
                 (float)total_features / stats.feature_counts.size());
        ROS_INFO("max: %d", 
                 *max_element(stats.feature_counts.begin(), stats.feature_counts.end()));
        ROS_INFO("min: %d", 
                 *min_element(stats.feature_counts.begin(), stats.feature_counts.end()));
    }
    
    ROS_INFO("\n===== loop count =====");
    ROS_INFO("loop total: %d", stats.loop_closures);

    double total_time = ros::Time::now().toSec() - stats.initial_time;  // 需要在程序开始时记录initial_time
    double avg_fps = stats.total_frames / total_time;
    ROS_INFO("\n======fps=====");
    ROS_INFO("total frame: %d", stats.total_frames);
    ROS_INFO("total time: %.2fs", total_time);
    ROS_INFO("averange fps: %.2f FPS", avg_fps);

    ROS_INFO("\n===== frame duration=====");
    if (!stats.frame_durations.empty()) {
        // 计算平均处理时间
        double avg_duration = stats.total_process_time / stats.frame_durations.size();
        
        // 计算最大/最小处理时间
        double max_duration = *std::max_element(stats.frame_durations.begin(), stats.frame_durations.end());
        double min_duration = *std::min_element(stats.frame_durations.begin(), stats.frame_durations.end());
        
        ROS_INFO("total frame %zu", stats.frame_durations.size());
        ROS_INFO("avg_time %.4fms", avg_duration *1000);
        ROS_INFO("max time:%.4fms", max_duration*1000);
        ROS_INFO("min time: %.4fms", min_duration*1000);
    } else {
        ROS_INFO("no data");
    }
    
    
    exit(0);
}

// thread: visual-inertial odometry
void process()
{
    while (true)
    {
        std::vector<std::pair<std::vector<sensor_msgs::ImuConstPtr>, sensor_msgs::PointCloudConstPtr>> measurements;
        std::unique_lock<std::mutex> lk(m_buf);
        con.wait(lk, [&]
                 {
            return (measurements = getMeasurements()).size() != 0;
                 });
        lk.unlock();
        m_estimator.lock();
        for (auto &measurement : measurements)
        {
            auto img_msg = measurement.second;
            double dx = 0, dy = 0, dz = 0, rx = 0, ry = 0, rz = 0;
            for (auto &imu_msg : measurement.first)
            {
                double t = imu_msg->header.stamp.toSec();
                double img_t = img_msg->header.stamp.toSec() + estimator.td;
                if (t <= img_t)
                { 
                    if (current_time < 0)
                        current_time = t;
                    double dt = t - current_time;
                    ROS_ASSERT(dt >= 0);
                    current_time = t;
                    dx = imu_msg->linear_acceleration.x;
                    dy = imu_msg->linear_acceleration.y;
                    dz = imu_msg->linear_acceleration.z;
                    rx = imu_msg->angular_velocity.x;
                    ry = imu_msg->angular_velocity.y;
                    rz = imu_msg->angular_velocity.z;
                    estimator.processIMU(dt, Vector3d(dx, dy, dz), Vector3d(rx, ry, rz));
                    //printf("imu: dt:%f a: %f %f %f w: %f %f %f\n",dt, dx, dy, dz, rx, ry, rz);

                }
                else
                {
                    double dt_1 = img_t - current_time;
                    double dt_2 = t - img_t;
                    current_time = img_t;
                    ROS_ASSERT(dt_1 >= 0);
                    ROS_ASSERT(dt_2 >= 0);
                    ROS_ASSERT(dt_1 + dt_2 > 0);
                    double w1 = dt_2 / (dt_1 + dt_2);
                    double w2 = dt_1 / (dt_1 + dt_2);
                    dx = w1 * dx + w2 * imu_msg->linear_acceleration.x;
                    dy = w1 * dy + w2 * imu_msg->linear_acceleration.y;
                    dz = w1 * dz + w2 * imu_msg->linear_acceleration.z;
                    rx = w1 * rx + w2 * imu_msg->angular_velocity.x;
                    ry = w1 * ry + w2 * imu_msg->angular_velocity.y;
                    rz = w1 * rz + w2 * imu_msg->angular_velocity.z;
                    estimator.processIMU(dt_1, Vector3d(dx, dy, dz), Vector3d(rx, ry, rz));
                    //printf("dimu: dt:%f a: %f %f %f w: %f %f %f\n",dt_1, dx, dy, dz, rx, ry, rz);
                }
            }
            // set relocalization frame
            sensor_msgs::PointCloudConstPtr relo_msg = NULL;
            while (!relo_buf.empty())
            {
                relo_msg = relo_buf.front();
                relo_buf.pop();
            }
            if (relo_msg != NULL)
            {
                vector<Vector3d> match_points;
                double frame_stamp = relo_msg->header.stamp.toSec();
                for (unsigned int i = 0; i < relo_msg->points.size(); i++)
                {
                    Vector3d u_v_id;
                    u_v_id.x() = relo_msg->points[i].x;
                    u_v_id.y() = relo_msg->points[i].y;
                    u_v_id.z() = relo_msg->points[i].z;
                    match_points.push_back(u_v_id);
                }
                Vector3d relo_t(relo_msg->channels[0].values[0], relo_msg->channels[0].values[1], relo_msg->channels[0].values[2]);
                Quaterniond relo_q(relo_msg->channels[0].values[3], relo_msg->channels[0].values[4], relo_msg->channels[0].values[5], relo_msg->channels[0].values[6]);
                Matrix3d relo_r = relo_q.toRotationMatrix();
                int frame_index;
                frame_index = relo_msg->channels[0].values[7];
                estimator.setReloFrame(frame_stamp, frame_index, match_points, relo_t, relo_r);
            }

            ROS_DEBUG("processing vision data with stamp %f \n", img_msg->header.stamp.toSec());

            TicToc t_s;
            map<int, vector<pair<int, Eigen::Matrix<double, 7, 1>>>> image;
            for (unsigned int i = 0; i < img_msg->points.size(); i++)
            {
                int v = img_msg->channels[0].values[i] + 0.5;
                int feature_id = v / NUM_OF_CAM;
                int camera_id = v % NUM_OF_CAM;
                double x = img_msg->points[i].x;
                double y = img_msg->points[i].y;
                double z = img_msg->points[i].z;
                double p_u = img_msg->channels[1].values[i];
                double p_v = img_msg->channels[2].values[i];
                double velocity_x = img_msg->channels[3].values[i];
                double velocity_y = img_msg->channels[4].values[i];
                ROS_ASSERT(z == 1);
                Eigen::Matrix<double, 7, 1> xyz_uv_velocity;
                xyz_uv_velocity << x, y, z, p_u, p_v, velocity_x, velocity_y;
                image[feature_id].emplace_back(camera_id,  xyz_uv_velocity);
            }
            // 在process()函数的图像绘制逻辑中，添加欧拉角计算
            estimator.processImage(image, img_msg->header);

            ROS_INFO("-----------pointsbbbb----------: %.3f", img_msg->header.stamp.toSec());

            vector<cv::Point2f> keypoints;
            for (unsigned int i = 0; i < img_msg->points.size(); i++) {
                double p_u = img_msg->channels[1].values[i];
                double p_v = img_msg->channels[2].values[i];
                keypoints.emplace_back(p_u, p_v);
            }
            

            int current_feature_count = keypoints.size();

            //record keypoints 
            ROS_INFO("keypoints_count: %d", (int)keypoints.size());
            stats.feature_counts.push_back(keypoints.size());  // 记录当前帧特征点数量

            // 2. 跟踪成功率统计（在跟踪状态判断处添加）
            Vector3d current_pos = estimator.Ps[estimator.frame_count];
            // 检查当前帧位置是否为有效值（非NaN且非零向量，根据实际输出调整）
            if (current_pos.norm() < 1e-6 || current_pos.x() != current_pos.x()) {
                // 姿态无效（ norms接近0或含NaN），视为跟踪丢失
                stats.lost_frames++;
                ROS_WARN("losing the %d frame ,losing rate: %.2f%%", 
                        stats.total_frames, 
                        (float)stats.lost_frames / stats.total_frames * 100);
            } else {
                // 姿态有效，视为跟踪正常
                ROS_INFO("success %d frame, key point_count: %d, success rate : %.2f%% ", stats.total_frames, current_feature_count,(1-(float)stats.lost_frames / stats.total_frames) *100 );
            }

            // 获取当前相机姿态（四元数，通常存于estimator的姿态变量中）
            int i = WINDOW_SIZE - 1;
            Quaterniond R = Quaterniond(estimator.Rs[i] * estimator.ric[0]);
            // 假设estimator有四元数成员变量，如Q[frame_count]（w, x, y, z顺序）
            Matrix3d camera_R_world = estimator.Rs[i] * estimator.ric[0];
            Vector3d camera_euler_world = Utility::R2ypr(camera_R_world);
            printf("相机姿态: Yaw=%.2f°, Pitch=%.2f°, Roll=%.2f°\n", 
                    camera_euler_world.x(), camera_euler_world.y(), camera_euler_world.z());
            // 2. 转换为角度（可选，更直观）
            double roll = camera_euler_world.z() ;
            double pitch = camera_euler_world.y() ;
            double yaw = - camera_euler_world.x() ;
            // 3. 输出欧拉角日志（与位置坐标对应）
            ROS_INFO("euler(Roll, Pitch, Yaw): (%.2f*, %.2f*, %.2f*)", roll, pitch, yaw);

            // 获取相机位置坐标
            Eigen::Vector3d current_pose = estimator.Ps[i] + estimator.Rs[i] * estimator.tic[0];
            ROS_INFO("pos(X, Y, Z): (%.2f, %.2f, %.2f)", 
                    current_pose.x(), current_pose.y(), current_pose.z());

            stats.total_frames++;
            stats.frames_since_last_check++;
        
            // 计算帧率：每1秒统计一次
            double current_time = ros::Time::now().toSec();
            if (current_time - stats.last_fps_time >= 1.0) {  // 间隔1秒
                // 帧率 = 帧数 / 时间间隔
                stats.current_fps = stats.frames_since_last_check / (current_time - stats.last_fps_time);
                
                // 输出帧率信息
                ROS_INFO("right now%.2f FPS (1s did %d frame)", 
                        stats.current_fps, stats.frames_since_last_check);
                
                // 重置计数器
                stats.last_fps_time = current_time;
                stats.frames_since_last_check = 0;

            }


            double process_end_time = ros::Time::now().toSec();
            
            // 计算从IMU输入到帧处理完成的耗时（秒）
            double frame_duration = process_end_time - stats.imu_input_time;
            
            // 存储并累加耗时
            stats.frame_durations.push_back(frame_duration);
            stats.total_process_time += frame_duration;
            
            // 输出当前帧的处理时间（每帧输出一次）
            ROS_INFO("the %d frame use:%.4f s",
                    stats.total_frames, frame_duration);
                

            // 绘制图像部分（保持不变）
            m_image.lock();
            if (cv_ptr) {
                cv::Mat img_with_info = draw_features_and_pose(cv_ptr->image, keypoints, current_pose, roll, pitch, yaw);  // 传入欧拉角用于绘制
                
                // 发布图像逻辑（保持不变）
                sensor_msgs::ImagePtr pub_img = cv_bridge::CvImage(
                    img_msg->header, 
                    sensor_msgs::image_encodings::MONO8,
                    img_with_info
                ).toImageMsg();
                
                pub_img->width = img_with_info.cols;
                pub_img->height = img_with_info.rows;
                img_pub.publish(pub_img);
            }
            m_image.unlock();


            double whole_t = t_s.toc();
            printStatistics(estimator, whole_t);
            std_msgs::Header header = img_msg->header;
            header.frame_id = "world";

            pubOdometry(estimator, header);
            pubKeyPoses(estimator, header);
            pubCameraPose(estimator, header);
            pubPointCloud(estimator, header);
            pubTF(estimator, header);
            pubKeyframe(estimator);
            if (relo_msg != NULL)
                pubRelocalization(estimator);
            //ROS_ERROR("end: %f, at %f", img_msg->header.stamp.toSec(), ros::Time::now().toSec());
        }
        m_estimator.unlock();
        m_buf.lock();
        m_state.lock();
        if (estimator.solver_flag == Estimator::SolverFlag::NON_LINEAR)
            update();
        m_state.unlock();
        m_buf.unlock();
    }
}

int main(int argc, char **argv)
{
    ros::init(argc, argv, "vins_estimator");
    ros::NodeHandle n("~");
    ros::console::set_logger_level(ROSCONSOLE_DEFAULT_NAME, ros::console::levels::Info);
    stats.initial_time = ros::Time::now().toSec();
    readParameters(n);
    estimator.setParameter();
    img_pub = n.advertise<sensor_msgs::Image>("/image_with_features_and_pose", 10);
#ifdef EIGEN_DONT_PARALLELIZE
    ROS_DEBUG("EIGEN_DONT_PARALLELIZE");
#endif
    ROS_WARN("waiting for image and imu...");

    registerPub(n);


    ros::Subscriber sub_imu = n.subscribe(IMU_TOPIC, 100, imu_callback, ros::TransportHints().tcpNoDelay());
    ros::Subscriber sub_image = n.subscribe("/feature_tracker/feature", 100, feature_callback);
    ros::Subscriber sub_restart = n.subscribe("/feature_tracker/restart", 100, restart_callback);
    ros::Subscriber sub_relo_points = n.subscribe("/pose_graph/match_points", 100, relocalization_callback);
    ros::Subscriber sub_img = n.subscribe("/cam0/image_raw", 100, image_callback, ros::TransportHints().tcpNoDelay());
    ROS_INFO("tryingggggggggggggggggg: /cam0/image_raw");
    ros::Subscriber sub_loop = n.subscribe("/pose_graph/pose_graph_path", 100, loop_callback);

    signal(SIGINT, print_stats);


    std::thread measurement_process{process};
    ros::spin();

    return 0;
}
