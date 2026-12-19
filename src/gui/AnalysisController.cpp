#include "AnalysisController.h"
#include <QFileInfo>
#include <QtConcurrent/QtConcurrentRun>
#include <opencv2/imgcodecs.hpp>
#include "Predictor.h"
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <QPointF>
#include <QImage>
#include "BuildingExporter.h"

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
                    status_="Анализ завершен";
                }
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
        Q_EMIT selectionChanged();
        status_ = "Готов к работе";
        Q_EMIT stateChanged();
    }
}

void AnalysisController::analyze(const QUrl &imageUrl, bool useCuda,int profile,double threshold,double minArea,bool clearMask){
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
        config.threshold = threshold;
        config.minArea = minArea;
        config.morphology.enabled = clearMask;
        if(profile==0){
            config.inference.stride = 256;
            config.inference.weightBlending = false;
        }
        else if(profile==1){
            config.inference.stride = 128;
            config.inference.weightBlending = true;
            config.inference.useTTA = true;
        }
        else if(profile==2){

            config.inference.stride = 128;
            config.inference.weightBlending = true;
            config.inference.useTTA = true;

            config.morphology.openingIterations = 0;
            config.morphology.closingIterations = 0;
            config.morphology.minComponentPixels = 20;


            config.inference.scales = {0.5, 1.0, 1.5};
        }
        else{
            busy_ = false;
            status_ = "Ошибка: Неизвестный профиль";
            Q_EMIT stateChanged();
            return;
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
    watcher_.waitForFinished();
}

QUrl AnalysisController::overlayUrl() const{
    return overlayUrl_;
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

bool AnalysisController::publishImage(){
    if(original_.empty() || result_.overlay.empty() || result_.mask.empty()){
        return false;
    }
    if(temporaryDir_.isValid() == false){
        return false;
    }
    resultVersion_++;

    QString overlay_name = QString("overlay_%1.png").arg(resultVersion_);
    QString mask_name = QString("mask_%1.png").arg(resultVersion_);

    QString overlay_path = temporaryDir_.filePath(overlay_name);
    QString mask_path = temporaryDir_.filePath(mask_name);
    try{
        bool overlay_written = cv::imwrite(overlay_path.toStdString(), result_.overlay);
        bool mask_written = cv::imwrite(mask_path.toStdString(), result_.mask);
        if(!overlay_written || !mask_written){
            throw std::runtime_error("Ошибка при сохранении изображений");
        }
    }
    catch(const std::exception& e){
        status_ = QString("Ошибка при сохранении изображений: %1").arg(e.what());
        return false;
    }

    overlayUrl_ = QUrl::fromLocalFile(overlay_path);
    maskUrl_ = QUrl::fromLocalFile(mask_path);
    return true;
}

void AnalysisController::selectBuilding(double u, double v){
    selectedIndex_ = -1;
    if(result_.buildings.empty()||original_.empty()||u < 0.0 || u >= 1.0 || v < 0.0 || v >= 1.0||busy_||!hasResults()){
        Q_EMIT selectionChanged();
        return;
    }
    
    cv::Point2f point(static_cast<float>(u * original_.cols),static_cast<float>(v * original_.rows));
    for(size_t i=0; i<result_.buildings.size(); ++i){
        const BuildingCandidate& building = result_.buildings[i];
        if(cv::pointPolygonTest(building.polygon, point, false) >= 0){
            selectedIndex_ = static_cast<int>(i);
            break;
        }
    }
    Q_EMIT selectionChanged();
}

QVariantMap AnalysisController::selectedBuilding() const{
    QVariantMap map;
    if(selectedIndex_>=0 && selectedIndex_<result_.buildings.size()){
        const BuildingCandidate& building = result_.buildings[selectedIndex_];
        map["id"] = building.id;
        map["area"] = building.area;
        map["perimeter"] = building.perimeter;
        map["compactness"] = building.compactness;
        map["solidity"] = building.solidity;
        map["aspectRatio"] = building.aspectRatio;
        map["center_x"] = building.center.x;
        map["center_y"] = building.center.y;
    }
    return map;
}

QVariantList AnalysisController::selectedPolygon() const{
    QVariantList list;
    if(selectedIndex_>=0 && selectedIndex_<result_.buildings.size()){
        const BuildingCandidate& building = result_.buildings[selectedIndex_];
        for(const cv::Point& point : building.polygon){
            QPointF map;
            map.setX(static_cast<double>(point.x) / original_.cols);
            map.setY(static_cast<double>(point.y) / original_.rows);
            list.append(map);
        }
    }
    return list;
}

void AnalysisController::saveImage(const QUrl& fileUrl, int mode){
    if(original_.empty() || result_.overlay.empty() || result_.mask.empty()){
        status_ = "Ошибка: Нет результатов для сохранения";
        Q_EMIT stateChanged();
        return;
    }
    if(fileUrl.isEmpty() || !fileUrl.isValid()||!fileUrl.isLocalFile()){
        status_ = "Ошибка: Неверный путь для сохранения";
        Q_EMIT stateChanged();
        return;
    }
    if(busy_){
        status_ = "Ошибка: Анализ в процессе, подождите завершения";
        Q_EMIT stateChanged();
        return;
    }
    if(!hasResults()){
        status_ = "Ошибка: Нет результатов для сохранения";
        Q_EMIT stateChanged();
        return;
    }
    cv::Mat image;
    switch(mode){
        case 0:
            image = original_;
            break;
        case 1:
            image = result_.overlay;
            break;
        case 2:
            image = result_.mask;
            break;
        default:
            status_ = "Ошибка: Неизвестный режим сохранения";
            Q_EMIT stateChanged();
            return;
    };
    auto format =image.channels()==1? QImage::Format_Grayscale8 : QImage::Format_BGR888;
    QImage qimage(image.data, image.cols, image.rows, image.step, format);
    bool saved = qimage.save(fileUrl.toLocalFile(),"PNG");
    if(!saved){
        status_ = "Ошибка: Не удалось сохранить изображение";
    }
    else{
        status_ = "Изображение успешно сохранено";
    }
    Q_EMIT stateChanged();
}
void AnalysisController::saveJson(const QUrl& fileUrl){
    if(original_.empty() || result_.overlay.empty() || result_.mask.empty()){
        status_ = "Ошибка: Нет результатов для сохранения";
        Q_EMIT stateChanged();
        return;
    }
    if(fileUrl.isEmpty() || !fileUrl.isValid()||!fileUrl.isLocalFile()){
        status_ = "Ошибка: Неверный путь для сохранения";
        Q_EMIT stateChanged();
        return;
    }
    if(busy_){
        status_ = "Ошибка: Анализ в процессе, подождите завершения";
        Q_EMIT stateChanged();
        return;
    }
    if(!hasResults()){
        status_ = "Ошибка: Нет результатов для сохранения";
        Q_EMIT stateChanged();
        return;
    }

    try{
        exportBuildingsJson(result_.buildings, original_.size(), fileUrl.toLocalFile().toStdString());
        status_ = "JSON успешно сохранен";
    }

    catch(const std::exception &e){
        status_ = QString::fromUtf8(e.what());
    }

    Q_EMIT stateChanged();
}