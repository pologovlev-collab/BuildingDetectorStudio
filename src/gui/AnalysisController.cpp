#include "AnalysisController.h"
#include <QFileInfo>
#include <QtConcurrent/QtConcurrentRun>
#include <opencv2/imgcodecs.hpp>
#include "Predictor.h"

AnalysisController::AnalysisController(QObject *parent)
    : QObject(parent) {
        connect(&watcher_, &QFutureWatcher<JobResult>::finished, this, [this](){
            JobResult result = watcher_.result();
            if(!result.error.isEmpty()){
                status_="Ошибка: "+result.error;
            }
            else{
                original_ = result.image;
                result_ = result.analysis;
                if(!publishImage()){
                    status_="Ошибка: Не удалось опубликовать результаты";
                    maskUrl_ = QUrl();
                    overlayUrl_ = QUrl();
                }
                else{
                    status_="Результаты опубликованы";
                }
                status_="Анализ завершен";
            }
            busy_=false;
            Q_EMIT stateChanged(); 
        });
    }

int AnalysisController::modelIndex() const{
    return modelIndex_;
}

void AnalysisController::setModelIndex(int index){
    if (index != modelIndex_ && busy_ == false&& (index == 1 || index == 0)){
        modelIndex_ = index;
        clearResults();
        Q_EMIT modelChanged();
    }

}

QString AnalysisController::weightsPath() const{
    QString path = modelIndex_ == 1 ? "outputs/mixed_v3_dice/unet_best.pt" : "models/bds_unet_v1.pt";
    return path;
}

bool AnalysisController::modelAvailable() const{
    QFileInfo fileInfo(weightsPath());
    return fileInfo.exists() && fileInfo.isFile();
}

bool AnalysisController::useBatchNorm() const{
    return modelIndex_ == 1;
}

bool AnalysisController::busy() const{
    return busy_;
}

QString AnalysisController::status() const{
    return status_;
}

int AnalysisController::buildingCount() const{
    return result_.buildings.size();
}

void AnalysisController::clearResults(){
    if (busy_ == false){
        original_.release();
        result_ = AnalysisResult();
        overlayUrl_ = QUrl();
        maskUrl_ = QUrl();
        selectedIndex_ = -1;
        status_ = "Готов к работе";
        Q_EMIT stateChanged();
    }
}

void AnalysisController::analyze(const QUrl &imageUrl, bool useCuda,int profile,double threshold=0.45,double minArea,bool clearMaslk){
    if (busy_ == false){

        QString imagePath = imageUrl.toLocalFile();
        if (imagePath.isEmpty()){
            busy_ = false;
            status_ = "Ошибка: Путь к изображению пуст";
            Q_EMIT stateChanged();
            return;
        }
        if (!modelAvailable()){
            busy_ = false;
            status_ = "Ошибка: Модель недоступна";
            Q_EMIT stateChanged();
            return;
        }
        QString weights = weightsPath();
        bool batchNorm = useBatchNorm();

        AnalysisConfig config;
        if(profile==1){
            config.threshold = threshold;
            config.inference.stride = 256;
            config.inference.weightBlending = false;
            config.morphology.enabled = true;
            config.minArea = minArea;
        }
        else if(profile==2){
            config.threshold = threshold;
            config.inference.stride = 128;
            config.inference.weightBlending = true;
            config.inference.useTTA = true;
            config.morphology.enabled = true;
            config.minArea = minArea;
        }
        else{
            if(threshold ==0.45){
                threshold = 0.35;
            }
            config.threshold = threshold;
            config.minArea = minArea;
            config.inference.stride = 128;
            config.inference.weightBlending = true;
            config.morphology.enabled = true;
            config.inference.useTTA = true;

            config.morphology.openingIterations = 0;
            config.morphology.closingIterations = 0;
            config.morphology.minComponentPixels = 20;


            config.inference.scales = {0.5, 1.0, 1.5};
        }
        clearResults();
        busy_ = true;
        status_ = "Анализ изображения...";
        Q_EMIT stateChanged();

        auto future = QtConcurrent::run([imagePath, weights, batchNorm, useCuda, config](){
                JobResult result;
                try{
                    cv::Mat image =cv::imread(imagePath.toStdString(), cv::IMREAD_COLOR);
                    if(image.empty()){
                        throw std::runtime_error("Ошибка: Не удалось загрузить изображение");
                    }
                    Predictor predictor(weights.toStdString(), useCuda, batchNorm);
                    result.analysis = analyzeImage(predictor, image, config);
                    result.image = image;
                }
                catch(const std::exception& e){
                    result.error = QString::fromUtf8(e.what());
                }
                return result; });
        watcher_.setFuture(future);

    }
}
AnalysisController::~AnalysisController(){
    watcher_.cancel();
    watcher_.waitForFinished();
}

QUrl AnalysisController::overlayUrl() const{
    return overlayUrl_;
}

QUrl AnalysisController::maskUrl() const{
    return maskUrl_;
}

QUrl AnalysisController::maskUrl() const{
    return maskUrl_;
}

bool AnalysisController::hasResults() const{
    if(overlayUrl_.isEmpty() ||!overlayUrl_.isValid() || maskUrl_.isEmpty()||!maskUrl_.isValid()){
        return false;
    }
    return resultVersion_ > 0;
}

int AnalysisController::resultVersion() const{
    return resultVersion_;
}

QTemporaryDir AnalysisController::temporaryDir() const{
    return temporaryDir_;
}

bool AnalysisController::publishImage(){
    if(original_.empty() || result_.overlay.empty() || result_.mask.empty()){
        return false;
    }
    if(temporaryDir_.isValid() == false){
        return false;
    }
    resultVersion_++;

    Qstring overlay_name = QString("overlay_%1.png").arg(resultVersion_);
    Qstring mask_name = QString("mask_%1.png").arg(resultVersion_);

    QString overlay_path = temporaryDir_.path() + "/" + overlay_name;
    QString mask_path = temporaryDir_.path() + "/" + mask_name;

    cv::imwrite(overlay_path.toStdString(), result_.overlay);
    cv::imwrite(mask_path.toStdString(), result_.mask);

    overlayUrl_ = QUrl::fromLocalFile(overlay_path);
    maskUrl_ = QUrl::fromLocalFile(mask_path);

    Q_EMIT stateChanged();
    return true;
}

void AnalysisController::selectBuilding(double u, double v){
    if(result_.buildings.empty()){
        selectedIndex_ = -1;
        Q_EMIT selectionChanged();
        return;
    }
    if(u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0){
        selectedIndex_ = -1;
        Q_EMIT selectionChanged();
        return;
    }
    selectedIndex_ = -1;
    for(size_t i=0; i<result_.buildings.size(); ++i){
        const BuildingCandidate& building = result_.buildings[i];
        cv::Point2d center = building.center;
        double dx = u - center.x;
        double dy = v - center.y;
        if(pointPolygonTest(building.polygon, cv::Point2d(u, v), false) >= 0){
            selectedIndex_ = static_cast<int>(i);
            break;
        }
    }
    Q_EMIT selectionChanged();
}

QVariantMap selectedBuilding() const{
    QVariantMap map;
    if(selectedIndex_>=0 && selectedIndex_<result_.buildings.size()){
        const BuildingCandidate& building = result_.buildings[selectedIndex_];
        map["id"] = building.id;
        map["area"] = building.area;
        map["perimeter"] = building.perimeter;
        map["compactness"] = building.compactness;
        map["solidity"] = building.solidity;
        map["aspect_ratio"] = building.aspectRatio;
        map["center_x"] = building.center.x;
        map["center_y"] = building.center.y;
    }
    return map;
}

QVariantList selectedPolygon() const{
    QVariantList list;
    if(selectedIndex_>=0 && selectedIndex_<result_.buildings.size()){
        const BuildingCandidate& building = result_.buildings[selectedIndex_];
        for(const cv::Point2d& point : building.polygon){
            QPointF map;
            map.setX(point.x);
            map.setY(point.y);
            list.append(map);
        }
    }
    return list;
 }