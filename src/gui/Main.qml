import QtQuick
import QtQuick.Controls
import QtQuick.Dialogs
import QtQuick.Layouts
ApplicationWindow {
    id: window

    readonly property color backgroundColor: "#0D1117"
    readonly property color panelColor: "#161B22"
    readonly property color accentColor: "#2563EB"
    readonly property color textColor: "#F0F6FC"
    readonly property color secondaryColor: "#8B949E"

    readonly property int sidebarWidth: 340
    readonly property int panelPadding: 18
    readonly property int elementSpacing: 10
    readonly property int titleFontSize: 20
    readonly property int labelFontSize: 14
    readonly property int secondaryFontSize: 13
    readonly property int cornerRadius: 8
    readonly property int buttonHeight: 44

    property string analysisStatus: "Ожидание анализа"
    property int imageWidth: 0
    property int imageHeight: 0

    width:1200
    height:800
    visible:true
    title: "BuildingDetector Studio"
    color:window.backgroundColor
    header: ToolBar{
        background:Rectangle{
            color:window.backgroundColor
        }

        RowLayout{
            anchors.leftMargin:window.panelPadding
            anchors.rightMargin:window.panelPadding
            anchors.fill:parent
            spacing:window.elementSpacing
            Text{
                text:"BuildingDetector Studio"
                color: window.textColor
                size: window.titleFontSize
            }
            Item{
                Layout.fillWidth:true
            }

            Button{
                id:exBatt
                text:"Открыть"
                enabled: !controller.busy
                background:Rectangle{
                    color:window.accentColor
                    radius:window.cornerRadius
                }
                onClicked:{
                    picker.open()
                }
                contentItem:Text{
                    text:exBatt.text
                    color:"white"
                    font.pixelSize:window.titleFontSize
                    font.bold:true
                    horizontalAlignment:Text.AlignHCenter
                    verticalAlignment:Text.AlignVCenter
                }
            }
            Button{
                id:clouseButt
                enabled: !controller.busy
                text:"Закрыть"
                background:Rectangle{
                    color:window.accentColor
                    radius:window.cornerRadius
                }
                onClicked:{
                    photo.source=""
                    controller.clearResults()
                }
                contentItem:Text{
                    text:clouseButt.text
                    color:"white"
                    font.pixelSize:window.titleFontSize
                    font.bold:true
                    horizontalAlignment:Text.AlignHCenter
                    verticalAlignment:Text.AlignVCenter
                }
            }
            Button{
                id:downloadButt
                text:"Скачать"
                enabled: !controller.busy
                background:Rectangle{
                    color:window.accentColor
                    radius:window.cornerRadius
                }
                onClicked:{
                    
                }
                contentItem:Text{
                    text:exBatt.text
                    color:"white"
                    font.pixelSize:window.titleFontSize
                    font.bold:true
                    horizontalAlignment:Text.AlignHCenter
                    verticalAlignment:Text.AlignVCenter
                }
            }
        }

    }
    RowLayout{
        anchors.fill:parent
            Rectangle{
                id:rec
                radius:window.cornerRadius
                Layout.fillHeight:true
                Layout.preferredWidth: window.sidebarWidth
                color:window.panelColor
                Column{
                    anchors.top:parent.top
                    anchors.left:parent.left
                    anchors.right:parent.right
                    anchors.margins:window.panelPadding
                    spacing:window.elementSpacing
                    Text{
                        text:"Параметры анализа"
                        color:window.textColor
                        font.pixelSize:window.labelFontSize
                        font.bold:true
                    }
                    Text{
                        text:"Модель"
                        color:window.textColor
                        font.pixelSize:window.labelFontSize
                        font.bold:true
                    }
                    ComboBox{
                        id:modelSelector
                        width: parent.width
                        model:[
                            "U-Net V1 - базовая",
                            "U-Net V3 - улучшенная"
                        ]
                        currentIndex:controller.modelIndex
                        enabled: !controller.busy

                        onActivated:(index)=> {
                            controller.modelIndex = index
                        }

                    }

                    ComboBox{
                        id:profileSelector
                        width: parent.width
                        model:[
                            "Быстрый",
                            "Точный - TTA",
                            "Максимальный - TTA + Multiscale"
                        ]
                        currentIndex:controller.profileIndex
                        enabled: !controller.busy

                        onActivated:(index)=> {
                            controller.profileIndex = index
                        }

                    }
                    Text{
                        text: "Порог вероятности: " + thresholdSlider.value.toFixed(2)
                    }
                    Slider{
                        id:thresholdSlider
                        from:0.0
                        to:1.0
                        stepSize:0.05
                        value:controller.threshold
                        enabled: !controller.busy
                        
                    }
                    Text{
                        text: "Минимальная площадь: " + Math.round(minAreaSlider.value) + " px²"
                    }
                    Slider{
                        id:minAreaSlider
                        from:0
                        to:1000
                        stepSize:1
                        value:controller.minArea
                        enabled: !controller.busy
                       
                    }

                    CheckBox {
                        id: gpuSelector
                        text: "Использовать GPU (CUDA)"
                        palette.windowText: window.textColor
                        font.pixelSize:window.labelFontSize
                        checked: true
                        enabled: !controller.busy
                    }

                    CheckBox {
                        id:clearMaskSelector
                        text: "Очистить маску от шумов"
                        font.pixelSize:window.labelFontSize
                        checked: true
                        enabled: !controller.busy
                    }

                    Button{
                        text:controller.busy?"Анализ...":"Начать анализ"
                        enabled: !controller.busy 
                                  && photo.status === Image.Ready
                                  && controller.modelAvailable
                        onClicked: {
                            controller.analyze(
                            photo.source,
                            gpuSelector.checked,
                            profileSelector.currentIndex,
                            thresholdSlider.value,
                            minAreaSlider.value,
                            clearMaskSelector.checked);
                            window.analysisStatus = "Анализ завершён"
                        }
                    }

                    Text{
                        text:"найдено зданий: "+controller.buildingCount
                        palette.windowText: window.textColor
                        font.pixelSize:window.labelFontSize
                        font.bold:true
                    }
                    Text{
                        text:controller.status
                        palette.windowText: window.textColor
                        font.pixelSize:window.labelFontSize
                        font.bold:true
                    }
                    Column{
                        property var building: controller.selectedBuilding
                        visible: building.id!==undefined
                        spacing:window.elementSpacing
                        Text{
                            text:"Выбрано здание: "+building.id
                            palette.windowText: window.textColor
                            font.pixelSize:window.labelFontSize
                            font.bold:true
                        }
                        Text{
                            text:"Площадь: "+Math.round(building.area)+" px²"
                            palette.windowText: window.textColor
                            font.pixelSize:window.labelFontSize
                            font.bold:true
                        }
                        Text{
                            text:"Периметр: "+Math.round(building.perimeter)+" px"
                            palette.windowText: window.textColor
                            font.pixelSize:window.labelFontSize
                            font.bold:true
                        }
                        Text{
                            text:"компактность: "+building.compactness.toFixed(2)
                            palette.windowText: window.textColor
                            font.pixelSize:window.labelFontSize
                            font.bold:true
                        }
                        Text{
                            text:"коэф. вытянутости: "+building.solidity.toFixed(2)
                            palette.windowText: window.textColor
                            font.pixelSize:window.labelFontSize
                            font.bold:true
                        }
                        Text{
                            text:"Соотношение сторон: "+building.aspectRatio.toFixed(2)
                            palette.windowText: window.textColor
                            font.pixelSize:window.labelFontSize
                            font.bold:true
                        }
                    }

                    
                }

        }
        Rectangle{
            id:workspace
            Layout.fillHeight:true
            Layout.fillWidth:true
            radius:window.cornerRadius
            clip:true
            color:window.panelColor

            FileDialog{
                id:picker

                title:"Выбрать изображение"
                nameFilters:["картинки (*.png *.jpg *.jpeg)"]

                onAccepted:{
                    
                    photo.source=selectedFile
                }
            }

            Item {
                id: viewer
                anchors.fill: parent
                clip: true
                readonly property real fitScale:
                    photo.sourceSize.width > 0 && photo.sourceSize.height > 0
                    ? Math.min(width / photo.sourceSize.width,height / photo.sourceSize.height): 1.0

                ComboBox{
                    id:overlaySelector
                    anchors.bottom: parent.bottom
                    anchors.right: parent.right
                    anchors.margins: window.panelPadding
                    model:[
                        "Оригинал",
                        "Результат",
                        "Маска"
                    ]
                    currentIndex:controller.overlayIndex
                    enabled: !controller.busy && photo.status === Image.Ready

                    onActivated:(index)=> {
                        controller.overlayIndex = index
                    }
                }

                Image {
                    id: photo
                    source: ""
                    asynchronous: true
                    fillMode: Image.PreserveAspectFit

                    anchors.centerIn: parent
                    width: sourceSize.width * viewer.fitScale 
                    height: sourceSize.height * viewer.fitScale 

                    Image {
                        id: overlay
                        anchors.fill: parent
                        cache: false
                        asynchronous: true
                        source: {
                            if (!controller.hasResults) return ""
                            if (overlaySelector.currentIndex === 1)
                                return controller.overlayUrl
                            if (overlaySelector.currentIndex === 2)
                                return controller.maskUrl
                            return ""
                        }
                    }

                    Canvas{
                        id:canvas
                        anchors.fill: parent
                        visible: controller.hasResults && !controller.busy
                        property var points: controller.selectedPolygon

                        onPaint: {
                            var ctx = getContext("2d")
                            ctx.clearRect(0, 0, width, height)
                            ctx.lineWidth = 3
                            ctx.strokeStyle = "#22D3EE"
                            for(var i=0; i<points.length; ++i){
                                var building = points[i]
                                if(building.polygon.length < 2) continue
                                ctx.beginPath()
                                var firstPoint = building.polygon[0]
                                ctx.moveTo(firstPoint.x * photo.width, firstPoint.y * photo.height)
                                for(var j=1; j<building.polygon.length; ++j){
                                    var point = building.polygon[j]
                                    ctx.lineTo(point.x * photo.width, point.y * photo.height)
                                }
                                ctx.closePath()
                                ctx.stroke()
                            }
                        }
                    }

                    MouseArea{
                        anchors.fill: parent
                        enabled: controller.hasResults && !controller.busy
                        onClicked: {
                            var u = mouse.x / photo.width
                            var v = mouse.y / photo.height
                            controller.selectBuilding(u, v)
                        }
                    }
                }

            }

            Button{
                anchors.centerIn:parent
                visible:photo.status===Image.Null
    
                text:"Выберать Изображение"
                implicitWidth:220
                implicitHeight:48

                background:Rectangle{
                    radius:window.cornerRadius
                    color:window.panelColor
                }
                onClicked:picker.open()
            }
            Text{
                anchors.centerIn:parent
                visible:photo.status===Image.Loading
                text:"Загрузка изображения"
                color: "#F5F7FB"
            }
            Text {
                anchors.centerIn: parent
                visible: photo.status === Image.Error

                text: "Не удалось загрузить изображение"
                color: "#F87171"
            }
        }
    }

    footer:ToolBar{

        height:window.buttonHeight
        background:Rectangle{
            color:window.panelColor
        }

        RowLayout{
            anchors.fill: parent
            anchors.leftMargin:window.panelPadding
            anchors.rightMargin:window.panelPadding

            Label{
                text:window.analysisStatus
                color:window.textColor
                font.pixelSize:window.labelFontSize
            }
            Item{
                Layout.fillWidth:true
            }
            Label{
                text:window.imageWidth+" x "+window.imageHeight
                color:window.secondaryColor
                font.pixelSize:window.secondaryFontSize
            }
        }

    }
}