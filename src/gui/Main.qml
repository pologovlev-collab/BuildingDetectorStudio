import QtQuick
import QtQuick.Controls
import QtQuick.Dialogs
import QtQuick.Layouts
ApplicationWindow {
    width:1200
    height:800
    visible:true
    title: "BuildingDetector Studio"
    color:'#181616'
    header: ToolBar{
        background:Rectangle{
            color:"#172232"
        }

        RowLayout{
            anchors.leftMargin:20
            anchors.rightMargin:20
            anchors.fill:parent
            spacing:12
            Text{
                text:"BuildingDetector Studio"
                color: '#F5F7FB'
            }
            Item{
                Layout.fillWidth:true
            }
            Text {
            text: Math.round(viewer.zoom * 100) + "%"
            color: "#F5F7FB"
            }
            Button {
                id: vpisbatt
                text: "Вписать"
                background:Rectangle{
                    color:'#1558B8'
                    radius:10
                }
                onClicked: viewer.resetView()
                    contentItem:Text{
                    text:vpisbatt.text
                    color:"white"
                    font.pixelSize:15
                    font.bold:true
                    horizontalAlignment:Text.AlignHCenter
                    verticalAlignment:Text.AlignVCenter
                }
            }
            Button{
                id:exBatt
                text:"Открыть"
                enabled: !controller.busy
                background:Rectangle{
                    color:'#1558B8'
                    radius:10
                }
                onClicked:{
                    picker.open()
                }
                contentItem:Text{
                    text:exBatt.text
                    color:"white"
                    font.pixelSize:15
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
                    color:'#1558B8'
                    radius:10
                }
                onClicked:{
                    photo.source=""
                    viewer.resetView()
                    controller.clearResults()
                }
                contentItem:Text{
                    text:clouseButt.text
                    color:"white"
                    font.pixelSize:15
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
                radius:10
                Layout.fillHeight:true
                Layout.preferredWidth: 400
                color:"#202228"
                Column{
                    anchors.top:parent.top
                    anchors.left:parent.left
                    anchors.right:parent.right
                    anchors.margins:16
                    spacing:6
                    Text{
                        text:"Анализ"
                        color:"#F5F7FB"
                        font.pixelSize:20
                        font.bold:true
                    }
                    Text{
                        text:"Модель"
                        color:"#F5F7FB"
                        font.pixelSize:20
                        font.bold:true
                    }
                    ComboBox{
                        id:modelSelector
                        width: parent.width-32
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

                    CheckBox {
                        id: gpuSelector
                        text: "Использовать GPU (CUDA)"
                        color:"#F5F7FB"
                        font.pixelSize:16
                        checked: true
                        enabled: !controller.busy
                    }

                    ComboBox{
                        id:profileSelector
                        width: parent.width-32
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

                    Slider{
                        id:thresholdSlider
                        from:0.0
                        to:1.0
                        stepSize:0.05
                        value:controller.threshold
                        enabled: !controller.busy
                        onValueChanged: controller.threshold = value
                    }

                    Slider{
                        id:minAreaSlider
                        from:0
                        to:1000
                        stepSize:1
                        value:controller.minArea
                        enabled: !controller.busy
                        onValueChanged: controller.minArea = value
                    }

                    CheckBox {
                        id:clearMaskSelector
                        text: "Очистить маску"
                        color:"#F5F7FB"
                        font.pixelSize:16
                        checked: true
                        enabled: !controller.busy
                    }
                    Text{
                        text:"При включении используеться стандартная морфологическая очистка"
                        color:"#F5F7FB"
                        font.pixelSize:16
                        font.bold:true
                    }

                    Button{
                        text:controller.busy?"Анализ...":"Начать анализ"
                        enabled: !controller.busy 
                                  && photo.status === Image.Ready
                                  && controller.modelAvailable
                        onClicked: controller.analyze(
                            photo.source,
                            gpuSelector.checked
                        );
                    }

                    Text{
                        text:"найдено зданий: "+controller.buildingCount
                        color:"#F5F7FB"
                        font.pixelSize:16
                        font.bold:true
                    }
                    Text{
                        text:controller.status
                        color:"#F5F7FB"
                        font.pixelSize:16
                        font.bold:true
                    }

                    
                }

        }
        Rectangle{
            id:workspace
            Layout.fillHeight:true
            Layout.fillWidth:true
            radius:10
            clip:true
            color:"#0E1724"

            FileDialog{
                id:picker

                title:"Выбрать изображение"
                nameFilters:["картинки (*.png *.jpg *.jpeg)"]

                onAccepted:{
                    viewer.resetView()
                    photo.source=selectedFile
                }
            }

            Item {
                id: viewer
                anchors.fill: parent
                clip: true

                property real zoom: 1.0

                // Коэффициент вписывания фотографии
                readonly property real fitScale:
                    photo.sourceSize.width > 0 && photo.sourceSize.height > 0
                    ? Math.min(
                        width / photo.sourceSize.width,
                        height / photo.sourceSize.height
                    )
                    : 1.0

                // Поля фотографии при масштабе 100%
                readonly property real marginX:
                    Math.max(0, (width - photo.sourceSize.width * fitScale) / 2)

                readonly property real marginY:
                    Math.max(0, (height - photo.sourceSize.height * fitScale) / 2)

                function resetView() {
                    zoom = 1.0
                    photo.x = (width - photo.width) / 2
                    photo.y = (height - photo.height) / 2
                }

                // Масштабирование относительно курсора
                function zoomAt(mouseX, mouseY, factor) {
                    if (photo.status !== Image.Ready ||
                        photo.width <= 0 || photo.height <= 0) {
                        return
                    }

                    // Координаты точки на фотографии
                    const u = (mouseX - photo.x) / photo.width
                    const v = (mouseY - photo.y) / photo.height

                    if (u < 0 || u > 1 || v < 0 || v > 1) {
                        return
                    }

                    const newZoom = Math.max(
                        1.0,
                        Math.min(5.0, zoom * factor)
                    )

                    if (newZoom === zoom) {
                        return
                    }

                    const ratio = newZoom / zoom

                    // Вычисляем положение ДО изменения масштаба
                    const newX = mouseX - (mouseX - photo.x) * ratio
                    const newY = mouseY - (mouseY - photo.y) * ratio

                    zoom = newZoom
                    photo.x = newX
                    photo.y = newY
                }

                // При изменении размеров окна снова вписываем фото
                onWidthChanged: {
                    if (photo.status === Image.Ready) resetView()
                }

                onHeightChanged: {
                    if (photo.status === Image.Ready) resetView()
                }
                ComboBox{
                    id:overlaySelector
                    anchors.bottom: parent.bottom
                    anchors.right: parent.right
                    anchors.margins: 16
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

                    width: sourceSize.width * viewer.fitScale * viewer.zoom
                    height: sourceSize.height * viewer.fitScale * viewer.zoom

                    onStatusChanged: {
                        if (status === Image.Ready) {
                            Qt.callLater(() => viewer.resetView())
                        }
                    }
                    onWidthChanged: {
                        if (status === Image.Ready && viewer.zoom === 1.0) {
                                Qt.callLater(() => viewer.resetView())
                        }
                    }

                    onHeightChanged: {
                        if (status === Image.Ready && viewer.zoom === 1.0) {
                            Qt.callLater(() => viewer.resetView())
                        }
                    }
                    Image {
                        id: overlay
                        anchors.fill: parent
                        caches: false
                        asynchronous: true
                        source: ""
                        if (controller.overlayIndex === 0) {
                            source = ""
                        } else if (controller.overlayIndex === 1) {
                            source = controller.overlayUrl
                        } else if (controller.overlayIndex === 2) {
                            source = controller.maskUrl
                        }
                    }
                }

                MouseArea {
                    anchors.fill: parent
                    enabled: photo.status === Image.Ready
                    hoverEnabled: true
                    acceptedButtons: Qt.LeftButton

                    cursorShape: viewer.zoom > 1.0
                        ? (pressed ? Qt.ClosedHandCursor : Qt.OpenHandCursor)
                        : Qt.ArrowCursor

                    // Перетаскивание только после увеличения
                    drag.target: viewer.zoom > 1.0 ? photo : null
                    drag.axis: Drag.XAndYAxis

                    // Ограничения для ручного перетаскивания
                    drag.minimumX: viewer.width - photo.width - viewer.marginX
                    drag.maximumX: viewer.marginX

                    drag.minimumY: viewer.height - photo.height - viewer.marginY
                    drag.maximumY: viewer.marginY

                    onWheel: (wheel) => {
                        if (wheel.angleDelta.y > 0) {
                            viewer.zoomAt(wheel.x, wheel.y, 1.15)
                        } else if (wheel.angleDelta.y < 0) {
                            viewer.zoomAt(wheel.x, wheel.y, 1 / 1.15)
                        }

                        wheel.accepted = true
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
                    radius:8
                    color:"#000"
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

}