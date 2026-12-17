#include "AnalysisController.h"
#include <QFileInfo>
#include <QtConcurrent/QtConcurrentRun>
#include <opencv2/imgcodecs.hpp>
#include "Predictor.h"

AnalysisController::AnalysisController(QObject *parent)
    : QObject(parent){}

int AnalysisController::modelIndex() const{
    return modelIndex_;
}

void AnalysisController::setModelIndex(int index){
    if (index != modelIndex_ && busy_ == false) {
        modelIndex_ = index;
        emit modelChanged();
    }
}

QString AnalysisController::weightsPath() const{
    Qstring path= modelIndex_ == 1 ? "outputs/mixed_v3_dice/unet_best.pt" : "models/bds_unet_v1.pt";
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
    if (busy_==false) {
        original_ = release();
        result_ = AnalysisResult();
        status_ = "Готов к работе";
        emit stateChanged();
    }
    
}

void analyze(const QUrl& imageUrl,bool useCuda){
    if(busy_==false){

        
        Qstring imagePath =imageUrl.toLocalFile();
        if(imagePath.empty()){
            busy_=false;
            status_="Ошибка: Путь к изображению пуст";
            emit stateChanged();
            return;
        }
        if(!modelAvailable()){
            busy_=false;
            status_="Ошибка: Модель недоступна";
            emit stateChanged();
            return;
        }
        QString weights =weightsPath();
        bool batchNorm = useBatchNorm();

        AnalysisConfig config;
        config.threshold = 0.45;
        config.inference.stride = 256;
        config.inference.weightBlending = false;
        config.morphology.enabled = true;
        busy_=true;
        status_="Анализ изображения...";
        emit stateChanged();

        auto future =QtConcurrent::run([imagePath, weights, batchNorm, useCuda, config](){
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
                    result.error = e.what();
                }
                return result;
            }
        );
        watcher_.setFuture(future);
        connect(&watcher_, &QFutureWatcher<JobResult>::finished, this, [this](){
            JobResult result = watcher_.result();
            if(!result.error.isEmpty()){
                status_="Ошибка: "+result.error;
            }
            else{
                original_ = result.image;
                result_ = result.analysis;
                status_="Анализ завершен";
            }
            busy_=false;
            emit stateChanged();
        });
    }
}
AnalysisController::~AnalysisController() {
    watcher_.cancel();
    watcher_.waitForFinished();
}


